//! Exclusive group residency, admission leases and closure-time health checks.

use super::Problem;
use super::child;
use super::discovery::{Live, Phase, View, Views};
use super::registry::{Entry, Registry};
use super::upstream;
use hyper::StatusCode;
use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio::task::{JoinError, JoinHandle, JoinSet};
use tokio::time::Instant;

const SHUTDOWN_LEASE_GRACE: Duration = Duration::from_secs(30);
static NEXT_SEQ: AtomicU64 = AtomicU64::new(1);

type LeaseResult = std::result::Result<Lease, Problem>;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum OwnerKey {
    Private(String),
    Shared(String),
}

fn owner_key(reg: &Registry, group: &str) -> OwnerKey {
    match &reg.config.groups[group].pool {
        Some(pool) => OwnerKey::Shared(pool.clone()),
        None => OwnerKey::Private(group.to_string()),
    }
}

enum Command {
    Acquire {
        seq: u64,
        group: String,
        model: String,
        deadline: Instant,
        reply: oneshot::Sender<LeaseResult>,
    },
    Cancel {
        seq: u64,
    },
    Release {
        generation: u64,
    },
    Suspect {
        generation: u64,
        addr: SocketAddr,
    },
    Probe {
        generation: u64,
        healthy: bool,
    },
    Shutdown,
}

struct Waiter {
    seq: u64,
    group: String,
    model: String,
    deadline: Instant,
    reply: oneshot::Sender<LeaseResult>,
}

/// A granted request's hold on a loaded group, released exactly once on drop.
pub(crate) struct Lease {
    pub(super) addr: SocketAddr,
    generation: u64,
    owner: mpsc::UnboundedSender<Command>,
}

impl Lease {
    pub(crate) fn suspect(&self) {
        let _ = self.owner.send(Command::Suspect {
            generation: self.generation,
            addr: self.addr,
        });
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let _ = self.owner.send(Command::Release { generation: self.generation });
    }
}

struct CancelGuard {
    owner: mpsc::UnboundedSender<Command>,
    seq: u64,
    armed: bool,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.owner.send(Command::Cancel { seq: self.seq });
        }
    }
}

/// Group residency owners sharing discovery views and the configuration registry.
pub(crate) struct Pools {
    reg: Arc<Registry>,
    pub(super) views: Arc<RwLock<Views>>,
    owners: BTreeMap<OwnerKey, mpsc::UnboundedSender<Command>>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
}

impl Drop for Pools {
    fn drop(&mut self) {
        for owner in self.owners.values() {
            let _ = owner.send(Command::Shutdown);
        }
    }
}

impl Pools {
    pub(crate) fn start(reg: Arc<Registry>) -> Pools {
        let views = Arc::new(RwLock::new(Views::default()));
        let mut groups_by_owner: BTreeMap<OwnerKey, Vec<String>> = BTreeMap::new();
        for (group, config) in &reg.config.groups {
            let key = match &config.pool {
                Some(pool) => OwnerKey::Shared(pool.clone()),
                None => OwnerKey::Private(group.clone()),
            };
            groups_by_owner.entry(key).or_default().push(group.clone());
        }
        {
            let mut views = views.write().unwrap_or_else(|e| e.into_inner());
            for (group, config) in &reg.config.groups {
                if config.eager {
                    views.starting.insert(group.clone());
                    views
                        .groups
                        .insert(group.clone(), View { phase: Phase::Loading, live: BTreeMap::new() });
                }
            }
        }
        let mut owners = BTreeMap::new();
        let mut tasks = Vec::new();
        for (key, groups) in groups_by_owner {
            let (tx, rx) = mpsc::unbounded_channel();
            let eager: Vec<String> = groups
                .iter()
                .filter(|group| reg.config.groups[*group].eager)
                .cloned()
                .collect();
            debug_assert!(eager.len() <= 1, "at most one eager group per owner");
            let owner = Owner {
                reg: reg.clone(),
                views: views.clone(),
                tx: tx.clone(),
                rx,
                eager,
                waiters: VecDeque::new(),
                state: State::Idle,
                exits: JoinSet::new(),
                pending_exits: 0,
                pending_ready: None,
                next_generation: 0,
                shutting_down: false,
                shutdown_grace: None,
            };
            let task = tokio::spawn(owner.run());
            owners.insert(key, tx);
            tasks.push(task);
        }
        Pools { reg, views, owners, tasks: Mutex::new(tasks) }
    }

    pub(crate) async fn acquire(&self, entry: &Entry, deadline: Instant) -> LeaseResult {
        let key = owner_key(&self.reg, &entry.group);
        let Some(owner) = self.owners.get(&key).cloned() else {
            return Err(Problem::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "proxy model group is unavailable".to_string(),
            ));
        };
        let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
        let (reply, reply_rx) = oneshot::channel();
        let mut cancel = CancelGuard { owner: owner.clone(), seq, armed: true };
        if owner
            .send(Command::Acquire {
                seq,
                group: entry.group.clone(),
                model: entry.id.clone(),
                deadline,
                reply,
            })
            .is_err()
        {
            return Err(Problem::new(StatusCode::SERVICE_UNAVAILABLE, "proxy pool is stopped".to_string()));
        }
        let result = reply_rx.await;
        cancel.armed = false;
        result.map_err(|_| Problem::new(StatusCode::SERVICE_UNAVAILABLE, "proxy pool is stopped".to_string()))?
    }

    /// Stop admission, cancel launches, allow live leases their grace then join every owner.
    pub(crate) async fn shutdown(&self) {
        for owner in self.owners.values() {
            let _ = owner.send(Command::Shutdown);
        }
        let tasks = {
            let mut tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *tasks)
        };
        for task in tasks {
            let _ = task.await;
        }
    }
}

enum Event {
    Command(Option<Command>),
    Exit(Option<std::result::Result<anyhow::Result<ExitStatus>, JoinError>>),
    Ready(std::result::Result<anyhow::Result<Live>, oneshot::error::RecvError>),
    Timer,
}

enum State {
    Idle,
    Loading(Launch),
    Loaded(Resident),
    Stopping(Stopping),
    Blocked,
}

struct Launch {
    group: String,
    generation: u64,
    models: Vec<String>,
    next: usize,
    members: Vec<Member>,
    deadline: Instant,
    started: Instant,
}

struct Member {
    id: String,
    stop: oneshot::Sender<()>,
    live: Option<Live>,
}

struct Resident {
    group: String,
    generation: u64,
    stops: Vec<oneshot::Sender<()>>,
    live: BTreeMap<String, Live>,
    leases: usize,
    draining: bool,
    failing: bool,
    blocked: bool,
}

struct Stopping {
    group: String,
    outcome: StopOutcome,
    unconfirmed: bool,
    started: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StopOutcome {
    Switch,
    Failed,
    Blocked,
    Shutdown,
}

impl StopOutcome {
    fn label(self) -> &'static str {
        match self {
            StopOutcome::Switch => "switch",
            StopOutcome::Failed => "failed",
            StopOutcome::Blocked => "blocked",
            StopOutcome::Shutdown => "shutdown",
        }
    }
}

struct Owner {
    reg: Arc<Registry>,
    views: Arc<RwLock<Views>>,
    tx: mpsc::UnboundedSender<Command>,
    rx: mpsc::UnboundedReceiver<Command>,
    eager: Vec<String>,
    waiters: VecDeque<Waiter>,
    state: State,
    exits: JoinSet<anyhow::Result<ExitStatus>>,
    pending_exits: usize,
    pending_ready: Option<oneshot::Receiver<anyhow::Result<Live>>>,
    next_generation: u64,
    shutting_down: bool,
    shutdown_grace: Option<Instant>,
}

async fn sleep_until_opt(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

impl Owner {
    async fn run(mut self) {
        if let Some(group) = self.eager.first().cloned() {
            self.start_launch(&group);
        }
        loop {
            self.drive();
            if self.shutting_down && matches!(self.state, State::Idle) {
                return;
            }
            let timer = self.next_deadline();
            let waiting_exits = self.pending_exits > 0;
            let awaiting_ready = self.pending_ready.is_some();
            let event = {
                let Owner { rx, exits, pending_ready, .. } = &mut self;
                tokio::select! {
                    biased;
                    command = rx.recv() => Event::Command(command),
                    exit = exits.join_next(), if waiting_exits => Event::Exit(exit),
                    ready = async {
                        match pending_ready.as_mut() {
                            Some(ready) => ready.await,
                            None => std::future::pending().await,
                        }
                    }, if awaiting_ready => Event::Ready(ready),
                    _ = sleep_until_opt(timer) => Event::Timer,
                }
            };
            match event {
                Event::Command(Some(command)) => self.on_command(command),
                Event::Command(None) => self.on_command(Command::Shutdown),
                Event::Exit(exit) => self.on_exit(exit),
                Event::Ready(ready) => self.on_ready(ready),
                Event::Timer => self.on_timer(),
            }
        }
    }

    fn drive(&mut self) {
        loop {
            self.expire_waiters(Instant::now());
            self.waiters.retain(|waiter| !waiter.reply.is_closed());
            let state = std::mem::replace(&mut self.state, State::Idle);
            match state {
                State::Idle => {
                    if self.shutting_down {
                        self.state = State::Idle;
                        return;
                    }
                    match self.waiters.front().map(|waiter| waiter.group.clone()) {
                        Some(group) => self.start_launch(&group),
                        None => {
                            self.state = State::Idle;
                            return;
                        }
                    }
                }
                State::Loading(launch) => {
                    self.state = State::Loading(launch);
                    return;
                }
                State::Stopping(stopping) => {
                    self.state = State::Stopping(stopping);
                    return;
                }
                State::Blocked => {
                    self.reject_all(StatusCode::SERVICE_UNAVAILABLE, "exclusive pool is blocked");
                    self.state = State::Blocked;
                    return;
                }
                State::Loaded(mut resident) => {
                    if self.shutting_down {
                        let expired = self.shutdown_grace.is_some_and(|grace| Instant::now() >= grace);
                        if resident.leases == 0 || expired {
                            self.begin_stop_from_loaded(resident, StopOutcome::Shutdown);
                        } else {
                            self.state = State::Loaded(resident);
                            return;
                        }
                    } else if resident.blocked || resident.failing {
                        if resident.leases == 0 {
                            let outcome = if resident.blocked {
                                StopOutcome::Blocked
                            } else {
                                StopOutcome::Failed
                            };
                            self.begin_stop_from_loaded(resident, outcome);
                        } else {
                            self.state = State::Loaded(resident);
                            return;
                        }
                    } else if let Some(front) = self.waiters.front() {
                        if front.group == resident.group {
                            if resident.draining {
                                resident.draining = false;
                                eprintln!("proxy: group '{}' serving again", resident.group);
                                self.publish(&resident.group, Phase::Loaded, resident.live.clone());
                            }
                            let group = resident.group.clone();
                            while let Some(waiter) = self.waiters.front() {
                                if waiter.group != group {
                                    break;
                                }
                                let waiter = self.waiters.pop_front().unwrap();
                                if waiter.reply.is_closed() {
                                    continue;
                                }
                                self.grant(&mut resident, waiter);
                            }
                            self.state = State::Loaded(resident);
                        } else {
                            if !resident.draining {
                                resident.draining = true;
                                eprintln!("proxy: group '{}' draining for switch", resident.group);
                                self.publish(&resident.group, Phase::Draining, resident.live.clone());
                            }
                            if resident.leases == 0 {
                                self.begin_stop_from_loaded(resident, StopOutcome::Switch);
                            } else {
                                self.state = State::Loaded(resident);
                                return;
                            }
                        }
                    } else {
                        if resident.draining {
                            resident.draining = false;
                            eprintln!("proxy: group '{}' serving again", resident.group);
                            self.publish(&resident.group, Phase::Loaded, resident.live.clone());
                        }
                        self.state = State::Loaded(resident);
                        return;
                    }
                }
            }
        }
    }

    fn start_launch(&mut self, group: &str) {
        debug_assert_eq!(self.pending_exits, 0);
        let models = self.reg.config.groups[group].models.clone();
        let generation = self.next_generation;
        self.next_generation += 1;
        let started = Instant::now();
        let deadline = started + self.reg.config.wait;
        eprintln!("proxy: group '{group}' loading (models: {})", models.join(", "));
        self.publish(group, Phase::Loading, BTreeMap::new());
        self.state = State::Loading(Launch {
            group: group.to_string(),
            generation,
            models,
            next: 0,
            members: Vec::new(),
            deadline,
            started,
        });
        self.spawn_member();
    }

    fn spawn_member(&mut self) {
        let model = match &self.state {
            State::Loading(launch) => match launch.models.get(launch.next) {
                Some(model) => model.clone(),
                None => {
                    self.finish_loaded();
                    return;
                }
            },
            _ => return,
        };
        let entry = self.reg.entries[&model].clone();
        match child::spawn(&entry, &mut self.exits) {
            Ok(worker) => {
                self.pending_exits += 1;
                let State::Loading(launch) = &mut self.state else { unreachable!() };
                launch.next += 1;
                launch.members.push(Member { id: model, stop: worker.stop, live: None });
                self.pending_ready = Some(worker.ready);
            }
            Err(err) => self.stop_loading(StopOutcome::Failed, false, Some(format!("{err:#}"))),
        }
    }

    fn finish_loaded(&mut self) {
        let State::Loading(launch) = std::mem::replace(&mut self.state, State::Idle) else {
            return;
        };
        let elapsed = launch.started.elapsed();
        let model_list = launch.models.join(", ");
        let mut live = BTreeMap::new();
        let mut stops = Vec::new();
        for member in launch.members {
            if let Some(state) = member.live {
                live.insert(member.id, state);
            }
            stops.push(member.stop);
        }
        self.publish(&launch.group, Phase::Loaded, live.clone());
        self.settle_starting(&launch.group);
        eprintln!(
            "proxy: group '{}' loaded in {:.2}s (models: {model_list})",
            launch.group,
            elapsed.as_secs_f64()
        );
        self.state = State::Loaded(Resident {
            group: launch.group,
            generation: launch.generation,
            stops,
            live,
            leases: 0,
            draining: false,
            failing: false,
            blocked: false,
        });
    }

    fn stop_loading(&mut self, outcome: StopOutcome, unconfirmed: bool, cause: Option<String>) {
        let State::Loading(launch) = std::mem::replace(&mut self.state, State::Idle) else {
            return;
        };
        let elapsed = launch.started.elapsed();
        self.pending_ready = None;
        for member in launch.members {
            let _ = member.stop.send(());
        }
        match &cause {
            Some(message) => {
                eprintln!(
                    "proxy: group '{}' launch failed after {:.2}s: {message}",
                    launch.group,
                    elapsed.as_secs_f64()
                );
                self.reject_group(&launch.group, StatusCode::SERVICE_UNAVAILABLE, message);
            }
            None => eprintln!("proxy: group '{}' stopping ({})", launch.group, outcome.label()),
        }
        let stopping = Stopping {
            group: launch.group,
            outcome,
            unconfirmed,
            started: Instant::now(),
        };
        self.finish_or_enter_stopping(stopping);
    }

    fn begin_stop_from_loaded(&mut self, resident: Resident, outcome: StopOutcome) {
        eprintln!("proxy: group '{}' stopping ({})", resident.group, outcome.label());
        if outcome == StopOutcome::Switch && !resident.live.is_empty() {
            // Bank each live child's final `/status` counters before terminating it so proxy-level
            // totals stay monotonic across exclusive-pool switches.
            let views = self.views.clone();
            let group = resident.group.clone();
            let addrs: Vec<SocketAddr> = resident.live.values().map(|l| l.addr).collect();
            let stops = resident.stops;
            tokio::spawn(async move {
                let mut fetches = tokio::task::JoinSet::new();
                for addr in addrs {
                    fetches.spawn(async move {
                        tokio::time::timeout(
                            Duration::from_millis(500),
                            upstream::get_json(addr, "/status", 64 * 1024),
                        )
                        .await
                        .ok()
                        .and_then(Result::ok)
                    });
                }
                let mut snaps = Vec::new();
                while let Some(joined) = fetches.join_next().await {
                    if let Ok(Some(v)) = joined {
                        snaps.push(v);
                    }
                }
                {
                    let mut v = views.write().unwrap_or_else(|e| e.into_inner());
                    for snap in &snaps {
                        v.banked.add_json(snap);
                    }
                    if let Some(gv) = v.groups.get_mut(&group) {
                        gv.live.clear();
                    }
                }
                for stop in stops {
                    let _ = stop.send(());
                }
            });
        } else {
            for stop in resident.stops {
                let _ = stop.send(());
            }
        }
        let stopping = Stopping {
            group: resident.group,
            outcome,
            unconfirmed: false,
            started: Instant::now(),
        };
        self.finish_or_enter_stopping(stopping);
    }

    fn finish_or_enter_stopping(&mut self, stopping: Stopping) {
        if self.pending_exits == 0 {
            self.complete_stop(stopping);
        } else {
            self.state = State::Stopping(stopping);
        }
    }

    fn complete_stop(&mut self, stopping: Stopping) {
        let elapsed = stopping.started.elapsed().as_secs_f64();
        if stopping.unconfirmed || stopping.outcome == StopOutcome::Blocked {
            let cause = if stopping.unconfirmed {
                "worker exit could not be confirmed"
            } else {
                "exclusive pool is blocked"
            };
            eprintln!("proxy: group '{}' blocked after {elapsed:.2}s: {cause}", stopping.group);
            self.publish(&stopping.group, Phase::Failed, BTreeMap::new());
            self.settle_starting(&stopping.group);
            self.reject_all(
                StatusCode::SERVICE_UNAVAILABLE,
                "exclusive pool could not confirm worker exit",
            );
            self.state = State::Blocked;
            return;
        }
        match stopping.outcome {
            StopOutcome::Failed => {
                eprintln!(
                    "proxy: group '{}' stopped in {elapsed:.2}s (failed)",
                    stopping.group
                );
                self.publish(&stopping.group, Phase::Failed, BTreeMap::new());
                self.settle_starting(&stopping.group);
            }
            StopOutcome::Switch | StopOutcome::Shutdown => {
                eprintln!(
                    "proxy: group '{}' stopped in {elapsed:.2}s ({})",
                    stopping.group,
                    stopping.outcome.label()
                );
                let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
                views.groups.remove(&stopping.group);
                views.starting.remove(&stopping.group);
            }
            StopOutcome::Blocked => unreachable!(),
        }
        self.state = State::Idle;
    }

    fn on_command(&mut self, command: Command) {
        match command {
            Command::Acquire { seq, group, model, deadline, reply } => {
                if self.shutting_down || matches!(self.state, State::Blocked) {
                    let _ = reply.send(Err(Problem::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "proxy pool is not accepting requests".to_string(),
                    )));
                    return;
                }
                self.waiters.push_back(Waiter { seq, group, model, deadline, reply });
            }
            Command::Cancel { seq } => {
                if let Some(pos) = self.waiters.iter().position(|waiter| waiter.seq == seq) {
                    self.waiters.remove(pos);
                }
            }
            Command::Release { generation } => {
                if let State::Loaded(resident) = &mut self.state {
                    if resident.generation == generation {
                        resident.leases = resident.leases.saturating_sub(1);
                    }
                }
            }
            Command::Suspect { generation, addr } => {
                if let State::Loaded(resident) = &self.state {
                    if resident.generation == generation && !resident.failing && !self.shutting_down {
                        let owner = self.tx.clone();
                        tokio::spawn(async move {
                            let healthy = upstream::healthy(addr).await;
                            let _ = owner.send(Command::Probe { generation, healthy });
                        });
                    }
                }
            }
            Command::Probe { generation, healthy } => {
                if healthy {
                    return;
                }
                let mut failed = None;
                if let State::Loaded(resident) = &mut self.state {
                    if resident.generation == generation && !resident.failing {
                        resident.failing = true;
                        failed = Some((resident.group.clone(), resident.live.clone()));
                    }
                }
                if let Some((group, live)) = failed {
                    eprintln!("proxy: group '{group}' child failed its health check; draining");
                    self.publish(&group, Phase::Draining, live);
                    self.reject_group(
                        &group,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "proxy child failed its health check",
                    );
                }
            }
            Command::Shutdown => {
                self.shutting_down = true;
                self.reject_all(StatusCode::SERVICE_UNAVAILABLE, "proxy is shutting down");
                let state = std::mem::replace(&mut self.state, State::Idle);
                match state {
                    State::Idle | State::Blocked => {}
                    State::Loading(_) => {
                        self.state = state;
                        self.stop_loading(StopOutcome::Shutdown, false, None);
                    }
                    State::Stopping(stopping) => self.state = State::Stopping(stopping),
                    State::Loaded(mut resident) => {
                        if resident.leases == 0 {
                            self.begin_stop_from_loaded(resident, StopOutcome::Shutdown);
                        } else {
                            resident.draining = true;
                            let group = resident.group.clone();
                            eprintln!(
                                "proxy: group '{group}' draining for shutdown ({} live lease(s))",
                                resident.leases
                            );
                            let live = resident.live.clone();
                            self.publish(&group, Phase::Draining, live);
                            self.shutdown_grace = Some(Instant::now() + SHUTDOWN_LEASE_GRACE);
                            self.state = State::Loaded(resident);
                        }
                    }
                }
            }
        }
    }

    fn on_exit(&mut self, res: Option<std::result::Result<anyhow::Result<ExitStatus>, JoinError>>) {
        self.pending_exits = self.pending_exits.saturating_sub(1);
        let confirmed = matches!(&res, Some(Ok(Ok(_))));
        let state = std::mem::replace(&mut self.state, State::Idle);
        match state {
            State::Loading(_) => {
                self.state = state;
                let cause = if confirmed {
                    match &res {
                        Some(Ok(Ok(status))) => format!("proxy child exited during launch ({status})"),
                        _ => "proxy child exited during launch".to_string(),
                    }
                } else {
                    "proxy child exit could not be confirmed".to_string()
                };
                self.stop_loading(StopOutcome::Failed, !confirmed, Some(cause));
            }
            State::Stopping(mut stopping) => {
                stopping.unconfirmed |= !confirmed;
                self.finish_or_enter_stopping(stopping);
            }
            State::Loaded(mut resident) => {
                let group = resident.group.clone();
                if !confirmed {
                    if !resident.failing {
                        resident.failing = true;
                        resident.blocked = true;
                        eprintln!("proxy: group '{group}' could not confirm a child exit; blocking pool");
                        self.publish(&group, Phase::Draining, resident.live.clone());
                        self.reject_all(
                            StatusCode::SERVICE_UNAVAILABLE,
                            "exclusive pool could not confirm a child exit",
                        );
                    }
                    if resident.leases == 0 {
                        self.begin_stop_from_loaded(resident, StopOutcome::Blocked);
                    } else {
                        self.state = State::Loaded(resident);
                    }
                } else {
                    if !resident.failing {
                        resident.failing = true;
                        eprintln!("proxy: group '{group}' lost a child; draining and failing");
                        self.publish(&group, Phase::Draining, resident.live.clone());
                        self.reject_group(
                            &group,
                            StatusCode::SERVICE_UNAVAILABLE,
                            "proxy child failed",
                        );
                    }
                    if resident.leases == 0 {
                        let outcome = if resident.blocked {
                            StopOutcome::Blocked
                        } else {
                            StopOutcome::Failed
                        };
                        self.begin_stop_from_loaded(resident, outcome);
                    } else {
                        self.state = State::Loaded(resident);
                    }
                }
            }
            other => self.state = other,
        }
    }

    fn on_ready(&mut self, res: std::result::Result<anyhow::Result<Live>, oneshot::error::RecvError>) {
        self.pending_ready = None;
        if !matches!(self.state, State::Loading(_)) {
            return;
        }
        match res {
            Ok(Ok(live)) => {
                let done = {
                    let State::Loading(launch) = &mut self.state else { unreachable!() };
                    if let Some(member) = launch.members.last_mut() {
                        member.live = Some(live);
                    }
                    launch.next >= launch.models.len()
                };
                if done {
                    self.finish_loaded();
                } else {
                    self.spawn_member();
                }
            }
            Ok(Err(err)) => {
                self.stop_loading(StopOutcome::Failed, false, Some(format!("{err:#}")));
            }
            Err(_) => self.stop_loading(
                StopOutcome::Failed,
                false,
                Some("proxy child readiness channel closed".to_string()),
            ),
        }
    }

    fn on_timer(&mut self) {
        let now = Instant::now();
        self.expire_waiters(now);
        let timed_out = matches!(&self.state, State::Loading(launch) if launch.deadline <= now);
        if timed_out {
            self.stop_loading(
                StopOutcome::Failed,
                false,
                Some("proxy group launch timed out".to_string()),
            );
        }
    }

    fn next_deadline(&self) -> Option<Instant> {
        let mut next = self.waiters.iter().map(|waiter| waiter.deadline).min();
        if let State::Loading(launch) = &self.state {
            next = Some(next.map_or(launch.deadline, |time| time.min(launch.deadline)));
        }
        if self.shutting_down && matches!(self.state, State::Loaded(_)) {
            if let Some(grace) = self.shutdown_grace {
                next = Some(next.map_or(grace, |time| time.min(grace)));
            }
        }
        next
    }

    fn expire_waiters(&mut self, now: Instant) {
        let mut kept = VecDeque::new();
        while let Some(waiter) = self.waiters.pop_front() {
            if waiter.reply.is_closed() {
                continue;
            }
            if waiter.deadline <= now {
                let _ = waiter.reply.send(Err(Problem::new(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timed out waiting for proxy model".to_string(),
                )));
            } else {
                kept.push_back(waiter);
            }
        }
        self.waiters = kept;
    }

    fn reject_group(&mut self, group: &str, status: StatusCode, message: &str) {
        let mut kept = VecDeque::new();
        while let Some(waiter) = self.waiters.pop_front() {
            if waiter.group == group {
                let _ = waiter.reply.send(Err(Problem::new(status, message.to_string())));
            } else {
                kept.push_back(waiter);
            }
        }
        self.waiters = kept;
    }

    fn reject_all(&mut self, status: StatusCode, message: &str) {
        while let Some(waiter) = self.waiters.pop_front() {
            let _ = waiter.reply.send(Err(Problem::new(status, message.to_string())));
        }
    }

    fn grant(&mut self, resident: &mut Resident, waiter: Waiter) {
        let Some(live) = resident.live.get(&waiter.model) else {
            let _ = waiter.reply.send(Err(Problem::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("model '{}' is not a member of group '{}'", waiter.model, resident.group),
            )));
            return;
        };
        let lease = Lease {
            addr: live.addr,
            generation: resident.generation,
            owner: self.tx.clone(),
        };
        resident.leases += 1;
        if let Err(_returned) = waiter.reply.send(Ok(lease)) {
            // Dropping the undelivered lease sends exactly one generation-tagged Release.
        }
    }

    fn publish(&self, group: &str, phase: Phase, live: BTreeMap<String, Live>) {
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        views.groups.insert(group.to_string(), View { phase, live });
    }

    fn settle_starting(&self, group: &str) {
        self.views
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .starting
            .remove(group);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proxy::config::Config;
    use crate::proxy::discovery::Phase;
    use crate::proxy::fixtures;
    use crate::proxy::registry::{DiarHost, Entry, Registry};
    use hyper::StatusCode;
    use std::sync::{Arc, Mutex, MutexGuard};
    use std::time::Duration;
    use tempfile::TempDir;
    use tokio::sync::oneshot;
    use tokio::task::JoinHandle;
    use tokio::time::Instant;

    static FIXTURE_LOCK: Mutex<()> = Mutex::new(());

    fn lock() -> MutexGuard<'static, ()> {
        FIXTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    const POOLS_YAML: &str = r#"
models:
  qwen4: {path: ./models/qwen4-hf}
  flint: {path: ./models/flint-Q4_K_M.gguf}
  inkling: {path: ./models/inkling-hf}
groups:
  coding: {models: [qwen4], startup: lazy, exclusive_pool: large}
  reasoning: {models: [flint], startup: lazy, exclusive_pool: large}
  solo: {models: [inkling], startup: lazy, exclusive_pool: other}
"#;

    fn audio_yaml(eager: bool, pool: Option<&str>) -> String {
        let startup = if eager { "eager" } else { "lazy" };
        let pool = pool.map(|p| format!(", exclusive_pool: {p}")).unwrap_or_default();
        format!(
            r#"
models:
  whisper: {{path: ./models/whisper-large-v3}}
  cohere: {{path: ./models/cohere-transcribe-2.0-nano}}
  hy-mt3: {{path: ./models/Hy-MT3-1.8B-Q4_K_M.gguf}}
  tts: {{path: ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice}}
  qwen4: {{path: ./models/qwen4-hf}}
  flint: {{path: ./models/flint-Q4_K_M.gguf}}
  inkling: {{path: ./models/inkling-hf}}
  dec: {{path: ./models/nemotron-decision.gguf}}
groups:
  audio: {{models: [whisper, cohere, hy-mt3, tts], startup: {startup}{pool}}}
  coding: {{models: [qwen4], startup: lazy, exclusive_pool: large}}
  reasoning: {{models: [flint], startup: lazy, exclusive_pool: large}}
  solo: {{models: [inkling], startup: lazy, exclusive_pool: other}}
  local: {{models: [dec], startup: lazy}}
"#
        )
    }

    struct Fixture {
        _models: TempDir,
        control: TempDir,
        reg: Arc<Registry>,
    }

    impl Fixture {
        fn entry(&self, id: &str) -> Entry {
            self.reg.entries[id].clone()
        }
    }

    fn fixture_yaml(yaml: &str, wait_s: u64) -> Fixture {
        let (models, _) = fixtures::demo();
        let mut cfg = Config::parse(yaml, models.path()).unwrap();
        cfg.wait = Duration::from_secs(wait_s);
        let host = DiarHost { metal: true, ..DiarHost::default() };
        let reg = Registry::inspect_with_devices(cfg, host).unwrap();
        let control = tempfile::tempdir().unwrap();
        for entry in reg.entries.values() {
            fixtures::fake(entry, control.path());
            fixtures::set_gate(control.path(), &entry.id, "go");
        }
        Fixture { _models: models, control, reg: Arc::new(reg) }
    }

    fn deadline(ms: u64) -> Instant {
        Instant::now() + Duration::from_millis(ms)
    }

    async fn enqueue(
        pools: &Arc<Pools>,
        entry: &Entry,
        deadline: Instant,
    ) -> JoinHandle<Result<Lease, Problem>> {
        let pools = pools.clone();
        let entry = entry.clone();
        let (started, rx) = oneshot::channel();
        let handle = tokio::spawn(async move {
            let _ = started.send(());
            pools.acquire(&entry, deadline).await
        });
        rx.await.unwrap();
        handle
    }

    fn expect_lease(res: Result<Lease, Problem>) -> Lease {
        match res {
            Ok(lease) => lease,
            Err(problem) => panic!("expected a lease, got {:?}", problem),
        }
    }

    fn expect_problem(res: Result<Lease, Problem>) -> Problem {
        match res {
            Err(problem) => problem,
            Ok(_) => panic!("expected a problem, got a lease"),
        }
    }

    async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
        let started = std::time::Instant::now();
        while !cond() {
            assert!(started.elapsed() < Duration::from_secs(20), "timed out waiting for {what}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn phase(pools: &Pools, group: &str) -> Option<Phase> {
        pools.views.read().unwrap().groups.get(group).map(|v| v.phase)
    }

    async fn wait_phase(pools: &Pools, group: &str, want: Phase) {
        wait_until(&format!("phase {want:?} for group {group}"), || {
            phase(pools, group) == Some(want)
        })
        .await;
    }

    fn first_event(lines: &[String], id: &str, event: &str) -> usize {
        let needle = format!("{id} {event}");
        let prefix = format!("{needle} ");
        lines
            .iter()
            .position(|l| l == &needle || l.starts_with(&prefix))
            .unwrap_or_else(|| panic!("missing event {needle}: {lines:?}"))
    }

    fn last_event(lines: &[String], id: &str, event: &str) -> usize {
        let needle = format!("{id} {event}");
        let prefix = format!("{needle} ");
        lines
            .iter()
            .rposition(|l| l == &needle || l.starts_with(&prefix))
            .unwrap_or_else(|| panic!("missing event {needle}: {lines:?}"))
    }

    fn starts_order(lines: &[String], ids: &[&str]) -> Vec<String> {
        lines
            .iter()
            .filter_map(|line| {
                let mut parts = line.split_whitespace();
                let id = parts.next()?;
                (parts.next() == Some("start") && ids.contains(&id)).then(|| id.to_string())
            })
            .collect()
    }

    #[tokio::test]
    async fn eager_and_single_flight() {
        let _guard = lock();

        // Unpooled eager audio: sequential launch, waiting request not admitted until the
        // last member is ready, and warm unpooled groups stay resident.
        let fx = fixture_yaml(&audio_yaml(true, None), 5);
        fixtures::clear_gate(fx.control.path(), "tts", "go");
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        {
            let views = pools.views.read().unwrap();
            assert!(views.starting.contains("audio"));
            assert_eq!(views.groups["audio"].phase, Phase::Loading);
        }
        let audio_waiter = enqueue(&pools, &fx.entry("whisper"), deadline(8000)).await;
        for id in ["whisper", "cohere", "hy-mt3"] {
            fixtures::wait_event(fx.control.path(), id, "ready").await;
        }
        fixtures::wait_event(fx.control.path(), "tts", "start").await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!audio_waiter.is_finished(), "requests wait for every child to be ready");
        let lines = fixtures::events(fx.control.path());
        assert_eq!(
            starts_order(&lines, &["whisper", "cohere", "hy-mt3", "tts"]),
            ["whisper", "cohere", "hy-mt3", "tts"]
        );
        assert!(first_event(&lines, "whisper", "ready") < first_event(&lines, "cohere", "start"));
        assert!(first_event(&lines, "cohere", "ready") < first_event(&lines, "hy-mt3", "start"));
        assert!(first_event(&lines, "hy-mt3", "ready") < first_event(&lines, "tts", "start"));
        fixtures::set_gate(fx.control.path(), "tts", "go");
        let audio_lease =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), audio_waiter).await.unwrap().unwrap());
        wait_phase(&pools, "audio", Phase::Loaded).await;
        assert!(!pools.views.read().unwrap().starting.contains("audio"));
        assert_eq!(fixtures::start_pids(fx.control.path(), "whisper").len(), 1);
        drop(audio_lease);

        // Unpooled lazy group stays warm once loaded.
        let dec = expect_lease(pools.acquire(&fx.entry("dec"), deadline(8000)).await);
        wait_phase(&pools, "local", Phase::Loaded).await;
        let dec_pid = fixtures::start_pids(fx.control.path(), "dec")[0];
        drop(dec);

        // Single-flight: concurrent misses launch once, and all receive leases.
        fixtures::clear_gate(fx.control.path(), "qwen4", "go");
        let mut waiters = Vec::new();
        for _ in 0..5 {
            waiters.push(enqueue(&pools, &fx.entry("qwen4"), deadline(8000)).await);
        }
        fixtures::wait_event(fx.control.path(), "qwen4", "start").await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(fixtures::start_pids(fx.control.path(), "qwen4").len(), 1, "starts while loading");
        for waiter in &waiters {
            assert!(!waiter.is_finished());
        }
        // A cancelled waiter does not abort the launch already in progress.
        let cancelled = waiters.pop().unwrap();
        cancelled.abort();
        let _ = cancelled.await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(fixtures::start_pids(fx.control.path(), "qwen4").len(), 1);
        assert_eq!(waiters.len(), 4);
        for waiter in &waiters {
            assert!(!waiter.is_finished());
        }
        fixtures::set_gate(fx.control.path(), "qwen4", "go");
        let mut leases = Vec::new();
        for waiter in waiters {
            leases.push(expect_lease(
                tokio::time::timeout(Duration::from_secs(15), waiter).await.unwrap().unwrap(),
            ));
        }
        assert_eq!(fixtures::start_pids(fx.control.path(), "qwen4").len(), 1);
        let qwen_addr = leases[0].addr;
        assert!(leases.iter().all(|l| l.addr == qwen_addr));
        wait_phase(&pools, "coding", Phase::Loaded).await;

        // Unpooled eager audio and lazy unpooled group are unchanged while a pool serves.
        let dec2 = expect_lease(pools.acquire(&fx.entry("dec"), deadline(2000)).await);
        assert_eq!(fixtures::start_pids(fx.control.path(), "dec"), [dec_pid]);
        drop(dec2);
        let whisper2 = expect_lease(pools.acquire(&fx.entry("whisper"), deadline(2000)).await);
        assert_eq!(fixtures::start_pids(fx.control.path(), "whisper").len(), 1);
        drop(whisper2);

        // An unrelated pool still serves while the large pool drains for a switch.
        let held = leases.pop().unwrap();
        for lease in leases {
            drop(lease);
        }
        let flint_waiter = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        wait_phase(&pools, "coding", Phase::Draining).await;
        let solo = expect_lease(pools.acquire(&fx.entry("inkling"), deadline(2000)).await);
        wait_phase(&pools, "solo", Phase::Loaded).await;
        assert!(!flint_waiter.is_finished());
        drop(held);
        let flint_lease =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), flint_waiter).await.unwrap().unwrap());
        wait_phase(&pools, "reasoning", Phase::Loaded).await;
        drop(flint_lease);
        drop(solo);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);

        // Pooled eager audio: a switch waits for every sibling lease, then reaps all old
        // members before spawning the replacement.
        let fx = fixture_yaml(&audio_yaml(true, Some("large")), 5);
        fixtures::clear_gate(fx.control.path(), "tts", "go");
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        fixtures::wait_event(fx.control.path(), "tts", "start").await;
        fixtures::set_gate(fx.control.path(), "tts", "go");
        wait_phase(&pools, "audio", Phase::Loaded).await;
        let whisper = expect_lease(pools.acquire(&fx.entry("whisper"), deadline(5000)).await);
        let cohere = expect_lease(pools.acquire(&fx.entry("cohere"), deadline(5000)).await);
        let pending = enqueue(&pools, &fx.entry("qwen4"), deadline(8000)).await;
        wait_phase(&pools, "audio", Phase::Draining).await;
        drop(whisper);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!pending.is_finished()); // one sibling lease still held
        assert!(!fixtures::has_event(fx.control.path(), "cohere", "exit"));
        drop(cohere);
        let qwen4 =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), pending).await.unwrap().unwrap());
        wait_phase(&pools, "coding", Phase::Loaded).await;
        let lines = fixtures::events(fx.control.path());
        for id in ["whisper", "cohere", "hy-mt3", "tts"] {
            first_event(&lines, id, "exit");
        }
        let last_audio_exit = ["whisper", "cohere", "hy-mt3", "tts"]
            .iter()
            .map(|id| last_event(&lines, id, "exit"))
            .max()
            .unwrap();
        let first_qwen = first_event(&lines, "qwen4", "start");
        assert!(last_audio_exit < first_qwen, "old group must exit before replacement starts");
        drop(qwen4);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);
    }

    #[tokio::test]
    async fn fair_drain() {
        let _guard = lock();
        let fx = fixture_yaml(POOLS_YAML, 5);
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let l1 = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        let l2 = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        wait_phase(&pools, "coding", Phase::Loaded).await;

        let b1 = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        let b2 = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        let a2 = enqueue(&pools, &fx.entry("qwen4"), deadline(8000)).await;
        wait_phase(&pools, "coding", Phase::Draining).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!b1.is_finished() && !b2.is_finished() && !a2.is_finished());

        // Unrelated pool keeps serving while the switch drains.
        let other = expect_lease(pools.acquire(&fx.entry("inkling"), deadline(3000)).await);
        wait_phase(&pools, "solo", Phase::Loaded).await;

        drop(l2);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!b1.is_finished(), "switch waits for every held lease");
        drop(l1);
        let flint1 =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), b1).await.unwrap().unwrap());
        let flint2 =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), b2).await.unwrap().unwrap());
        assert_eq!(flint1.addr, flint2.addr);
        assert_eq!(fixtures::start_pids(fx.control.path(), "flint").len(), 1);
        let lines = fixtures::events(fx.control.path());
        assert!(last_event(&lines, "qwen4", "exit") < first_event(&lines, "flint", "start"));

        // The later qwen4 request closes admission again and waits for both flint leases.
        wait_phase(&pools, "reasoning", Phase::Draining).await;
        drop(flint1);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!a2.is_finished());
        drop(flint2);
        let qwen =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), a2).await.unwrap().unwrap());
        wait_phase(&pools, "coding", Phase::Loaded).await;
        let lines = fixtures::events(fx.control.path());
        assert_eq!(starts_order(&lines, &["qwen4", "flint"]), ["qwen4", "flint", "qwen4"]);
        assert!(last_event(&lines, "flint", "exit") < last_event(&lines, "qwen4", "start"));
        let pids = fixtures::start_pids(fx.control.path(), "qwen4");
        assert_eq!(pids.len(), 2);
        assert_ne!(pids[0], pids[1]);
        drop(qwen);
        drop(other);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);
    }

    #[tokio::test]
    async fn abandoned_switch() {
        let _guard = lock();

        // Cancelling the switch waiter reopens admission to the resident group without a restart.
        let fx = fixture_yaml(POOLS_YAML, 5);
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let l1 = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        let original_pid = fixtures::start_pids(fx.control.path(), "qwen4")[0];
        let b = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        wait_phase(&pools, "coding", Phase::Draining).await;
        let later_a = enqueue(&pools, &fx.entry("qwen4"), deadline(8000)).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!later_a.is_finished() && !b.is_finished());
        b.abort();
        let _ = b.await;
        let later_a_lease =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), later_a).await.unwrap().unwrap());
        assert_eq!(later_a_lease.addr, l1.addr, "later A admitted while original A lease is open");
        assert_eq!(fixtures::start_pids(fx.control.path(), "qwen4"), [original_pid]);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        drop(later_a_lease);
        drop(l1);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);

        // Expiring the switch waiter with 504 reopens admission the same way.
        let fx = fixture_yaml(POOLS_YAML, 5);
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let l1 = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        let original_pid = fixtures::start_pids(fx.control.path(), "qwen4")[0];
        let b = enqueue(&pools, &fx.entry("flint"), deadline(300)).await;
        wait_phase(&pools, "coding", Phase::Draining).await;
        let later_a = enqueue(&pools, &fx.entry("qwen4"), deadline(8000)).await;
        let expired = expect_problem(tokio::time::timeout(Duration::from_secs(5), b).await.unwrap().unwrap());
        assert_eq!(expired.status, StatusCode::GATEWAY_TIMEOUT);
        let later_a_lease =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), later_a).await.unwrap().unwrap());
        assert_eq!(later_a_lease.addr, l1.addr, "later A admitted while original A lease is open");
        assert_eq!(fixtures::start_pids(fx.control.path(), "qwen4"), [original_pid]);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        drop(later_a_lease);
        drop(l1);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);
    }

    #[tokio::test]
    async fn partial_failure() {
        let _guard = lock();

        // A group launch that times out before its last member reports a port is reaped
        // completely, fails its waiters with 503, and lets other groups continue.
        let fx = fixture_yaml(&audio_yaml(true, Some("large")), 1);
        fixtures::clear_gate(fx.control.path(), "tts", "go");
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let w = enqueue(&pools, &fx.entry("whisper"), deadline(8000)).await;
        let c = enqueue(&pools, &fx.entry("cohere"), deadline(8000)).await;
        let f = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        let failed_w =
            expect_problem(tokio::time::timeout(Duration::from_secs(15), w).await.unwrap().unwrap());
        let failed_c =
            expect_problem(tokio::time::timeout(Duration::from_secs(15), c).await.unwrap().unwrap());
        assert_eq!(failed_w.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(failed_c.status, StatusCode::SERVICE_UNAVAILABLE);
        let flint =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), f).await.unwrap().unwrap());
        wait_phase(&pools, "reasoning", Phase::Loaded).await;
        wait_phase(&pools, "audio", Phase::Failed).await;
        assert!(!pools.views.read().unwrap().starting.contains("audio"));
        let lines = fixtures::events(fx.control.path());
        for id in ["whisper", "cohere", "hy-mt3", "tts"] {
            assert_eq!(fixtures::event_count(fx.control.path(), id, "start"), 1);
            assert_eq!(fixtures::event_count(fx.control.path(), id, "exit"), 1);
        }
        let last_audio_exit = ["whisper", "cohere", "hy-mt3", "tts"]
            .iter()
            .map(|id| last_event(&lines, id, "exit"))
            .max()
            .unwrap();
        assert!(last_audio_exit < first_event(&lines, "flint", "start"));
        assert_eq!(fixtures::remaining_children(fx.control.path()), 1);

        // A fresh request retries the failed group from cold.
        drop(flint);
        fixtures::set_gate(fx.control.path(), "tts", "go");
        let retry = expect_lease(pools.acquire(&fx.entry("whisper"), deadline(8000)).await);
        wait_phase(&pools, "audio", Phase::Loaded).await;
        assert_eq!(fixtures::start_pids(fx.control.path(), "whisper").len(), 2);
        assert_eq!(fixtures::event_count(fx.control.path(), "flint", "exit"), 1);
        drop(retry);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);

        // Unpooled lazy audio: a failed member fails all queued requests with 503, while an
        // unrelated pool keeps serving, and a retry after fixing the child succeeds.
        let fx = fixture_yaml(&audio_yaml(false, None), 5);
        fixtures::set_gate(fx.control.path(), "cohere", "unhealthy");
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let w1 = enqueue(&pools, &fx.entry("whisper"), deadline(8000)).await;
        let w2 = enqueue(&pools, &fx.entry("whisper"), deadline(8000)).await;
        let c1 = enqueue(&pools, &fx.entry("cohere"), deadline(8000)).await;
        fixtures::wait_event(fx.control.path(), "whisper", "start").await;
        let flint = expect_lease(pools.acquire(&fx.entry("flint"), deadline(5000)).await);
        for waiter in [w1, w2, c1] {
            let problem =
                expect_problem(tokio::time::timeout(Duration::from_secs(15), waiter).await.unwrap().unwrap());
            assert_eq!(problem.status, StatusCode::SERVICE_UNAVAILABLE);
        }
        wait_phase(&pools, "audio", Phase::Failed).await;
        for id in ["whisper", "cohere"] {
            assert_eq!(fixtures::event_count(fx.control.path(), id, "exit"), 1);
        }
        wait_phase(&pools, "reasoning", Phase::Loaded).await;
        drop(flint);
        fixtures::clear_gate(fx.control.path(), "cohere", "unhealthy");
        let retry = expect_lease(pools.acquire(&fx.entry("whisper"), deadline(8000)).await);
        wait_phase(&pools, "audio", Phase::Loaded).await;
        assert_eq!(fixtures::start_pids(fx.control.path(), "whisper").len(), 2);
        assert_eq!(fixtures::start_pids(fx.control.path(), "cohere").len(), 2);
        drop(retry);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);
    }

    #[tokio::test]
    async fn stale_health() {
        let _guard = lock();

        // A failing health probe drains the group, fails waiters with 503 and allows a retry;
        // stale results from the previous generation cannot fail the replacement.
        let fx = fixture_yaml(POOLS_YAML, 5);
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let l1 = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        let gen1 = l1.generation;
        let old_addr = l1.addr;
        let pid1 = fixtures::start_pids(fx.control.path(), "qwen4")[0];
        fixtures::set_gate(fx.control.path(), "qwen4", "unhealthy");
        let flint_waiter = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        wait_phase(&pools, "coding", Phase::Draining).await;
        let queued = enqueue(&pools, &fx.entry("qwen4"), deadline(8000)).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!flint_waiter.is_finished() && !queued.is_finished());
        l1.suspect();
        let problem =
            expect_problem(tokio::time::timeout(Duration::from_secs(10), queued).await.unwrap().unwrap());
        assert_eq!(problem.status, StatusCode::SERVICE_UNAVAILABLE);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(fixtures::event_count(fx.control.path(), "qwen4", "exit"), 0);
        drop(l1);
        wait_phase(&pools, "coding", Phase::Failed).await;
        let flint =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), flint_waiter).await.unwrap().unwrap());
        wait_phase(&pools, "reasoning", Phase::Loaded).await;
        drop(flint);
        fixtures::clear_gate(fx.control.path(), "qwen4", "unhealthy");
        let l2 = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        let gen2 = l2.generation;
        assert!(gen2 > gen1);
        let qwen_pids = fixtures::start_pids(fx.control.path(), "qwen4");
        assert_eq!(qwen_pids.len(), 2);
        assert_ne!(qwen_pids[1], pid1);

        // A stale probe result or suspicion for the old generation is ignored.
        let key = owner_key(&fx.reg, "coding");
        pools
            .owners
            .get(&key)
            .unwrap()
            .send(Command::Probe { generation: gen1, healthy: false })
            .unwrap();
        let health = fixtures::event_count(fx.control.path(), "qwen4", "health");
        pools
            .owners
            .get(&key)
            .unwrap()
            .send(Command::Suspect { generation: gen1, addr: old_addr })
            .unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(fixtures::event_count(fx.control.path(), "qwen4", "health"), health);
        assert_eq!(phase(&pools, "coding"), Some(Phase::Loaded));
        assert_eq!(fixtures::event_count(fx.control.path(), "qwen4", "exit"), 1);
        assert_eq!(fixtures::remaining_children(fx.control.path()), 1);

        // Stale lease releases from the old generation do not count against the replacement.
        let l3 = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        pools
            .owners
            .get(&key)
            .unwrap()
            .send(Command::Release { generation: gen1 })
            .unwrap();
        let flint_waiter = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        wait_phase(&pools, "coding", Phase::Draining).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!flint_waiter.is_finished());
        drop(l2);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!flint_waiter.is_finished());
        drop(l3);
        let flint =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), flint_waiter).await.unwrap().unwrap());
        wait_phase(&pools, "reasoning", Phase::Loaded).await;
        drop(flint);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);

        // A health probe that completes while the old group is stopping is ignored.
        let fx = fixture_yaml(POOLS_YAML, 5);
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let l1 = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        fixtures::set_gate(fx.control.path(), "qwen4", "stall");
        fixtures::set_gate(fx.control.path(), "qwen4", "hold-exit");
        let health_before = fixtures::event_count(fx.control.path(), "qwen4", "health");
        l1.suspect();
        wait_until("in-flight health probe", || {
            fixtures::event_count(fx.control.path(), "qwen4", "health") > health_before
        })
        .await;
        let flint_waiter = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        drop(l1);
        fixtures::wait_event(fx.control.path(), "qwen4", "term").await;
        tokio::time::sleep(Duration::from_millis(2300)).await;
        assert!(!flint_waiter.is_finished());
        assert_eq!(phase(&pools, "reasoning"), None);
        fixtures::clear_gate(fx.control.path(), "qwen4", "hold-exit");
        let flint =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), flint_waiter).await.unwrap().unwrap());
        wait_phase(&pools, "reasoning", Phase::Loaded).await;
        assert_eq!(phase(&pools, "coding"), None);
        drop(flint);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);

        // Unexpected child death drains sibling leases before cleanup, fails waiting
        // requests for that group with 503 and supports a fresh retry.
        let fx = fixture_yaml(&audio_yaml(true, Some("large")), 5);
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        wait_phase(&pools, "audio", Phase::Loaded).await;
        let whisper = expect_lease(pools.acquire(&fx.entry("whisper"), deadline(5000)).await);
        let cohere = expect_lease(pools.acquire(&fx.entry("cohere"), deadline(5000)).await);
        let flint_waiter = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        wait_phase(&pools, "audio", Phase::Draining).await;
        let tts_waiter = enqueue(&pools, &fx.entry("tts"), deadline(8000)).await;
        fixtures::set_gate(fx.control.path(), "hy-mt3", "exit");
        fixtures::wait_event(fx.control.path(), "hy-mt3", "exit").await;
        let problem =
            expect_problem(tokio::time::timeout(Duration::from_secs(10), tts_waiter).await.unwrap().unwrap());
        assert_eq!(problem.status, StatusCode::SERVICE_UNAVAILABLE);
        tokio::time::sleep(Duration::from_millis(100)).await;
        for id in ["whisper", "cohere", "tts"] {
            assert_eq!(fixtures::event_count(fx.control.path(), id, "exit"), 0);
        }
        drop(whisper);
        tokio::time::sleep(Duration::from_millis(100)).await;
        for id in ["whisper", "cohere", "tts"] {
            assert_eq!(fixtures::event_count(fx.control.path(), id, "exit"), 0);
        }
        drop(cohere);
        let flint =
            expect_lease(tokio::time::timeout(Duration::from_secs(15), flint_waiter).await.unwrap().unwrap());
        wait_phase(&pools, "reasoning", Phase::Loaded).await;
        wait_phase(&pools, "audio", Phase::Failed).await;
        let lines = fixtures::events(fx.control.path());
        for id in ["whisper", "cohere", "hy-mt3", "tts"] {
            first_event(&lines, id, "exit");
        }
        let last_audio_exit = ["whisper", "cohere", "hy-mt3", "tts"]
            .iter()
            .map(|id| last_event(&lines, id, "exit"))
            .max()
            .unwrap();
        assert!(last_audio_exit < first_event(&lines, "flint", "start"));
        drop(flint);
        fixtures::clear_gate(fx.control.path(), "hy-mt3", "exit");
        let retry = expect_lease(pools.acquire(&fx.entry("whisper"), deadline(8000)).await);
        wait_phase(&pools, "audio", Phase::Loaded).await;
        assert_eq!(fixtures::start_pids(fx.control.path(), "whisper").len(), 2);
        drop(retry);
        pools.shutdown().await;
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);
    }

    #[tokio::test]
    async fn shutdown_loading() {
        let _guard = lock();

        // Shutdown during a partial eager launch rejects pending requests and reaps every
        // already-started child, including one that never reported a port.
        let fx = fixture_yaml(&audio_yaml(true, Some("large")), 30);
        fixtures::clear_gate(fx.control.path(), "tts", "go");
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let w = enqueue(&pools, &fx.entry("whisper"), deadline(20000)).await;
        let c = enqueue(&pools, &fx.entry("cohere"), deadline(20000)).await;
        let f = enqueue(&pools, &fx.entry("flint"), deadline(20000)).await;
        for id in ["whisper", "cohere", "hy-mt3"] {
            fixtures::wait_event(fx.control.path(), id, "ready").await;
        }
        fixtures::wait_event(fx.control.path(), "tts", "start").await;
        tokio::time::timeout(Duration::from_secs(15), pools.shutdown()).await.unwrap();
        for waiter in [w, c, f] {
            let problem = expect_problem(waiter.await.unwrap());
            assert_eq!(problem.status, StatusCode::SERVICE_UNAVAILABLE);
        }
        assert_eq!(
            fixtures::remaining_children(fx.control.path()),
            0,
            "{:?}",
            fixtures::events(fx.control.path())
        );
        let starts = fixtures::events(fx.control.path())
            .iter()
            .filter(|l| l.split_whitespace().nth(1) == Some("start"))
            .count();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let starts_after = fixtures::events(fx.control.path())
            .iter()
            .filter(|l| l.split_whitespace().nth(1) == Some("start"))
            .count();
        assert_eq!(starts, starts_after);

        // Shutdown waits for live leases before stopping workers, then joins everyone.
        let fx = fixture_yaml(POOLS_YAML, 5);
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let lease = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        let shutdown_pools = pools.clone();
        let shutdown = tokio::spawn(async move { shutdown_pools.shutdown().await });
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!shutdown.is_finished(), "shutdown must wait for the live lease");
        assert_eq!(fixtures::event_count(fx.control.path(), "qwen4", "exit"), 0);
        drop(lease);
        tokio::time::timeout(Duration::from_secs(15), shutdown).await.unwrap().unwrap();
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);
    }

    #[tokio::test]
    async fn blocked_reap() {
        let _guard = lock();

        // An unconfirmed child exit blocks the exclusive pool: queued and later requests get
        // 503, the replacement group never starts, and no child process remains.
        let fx = fixture_yaml(POOLS_YAML, 5);
        let pools = Arc::new(Pools::start(fx.reg.clone()));
        let lease = expect_lease(pools.acquire(&fx.entry("qwen4"), deadline(5000)).await);
        wait_phase(&pools, "coding", Phase::Loaded).await;
        let waiting = enqueue(&pools, &fx.entry("flint"), deadline(8000)).await;
        fixtures::set_gate(fx.control.path(), "qwen4", "unconfirmed-exit");
        drop(lease);
        let problem = expect_problem(
            tokio::time::timeout(Duration::from_secs(15), waiting).await.unwrap().unwrap(),
        );
        assert_eq!(problem.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(fixtures::start_pids(fx.control.path(), "qwen4").len(), 1);
        assert_eq!(fixtures::start_pids(fx.control.path(), "flint").len(), 0);
        assert_eq!(fixtures::remaining_children(fx.control.path()), 0);
        wait_phase(&pools, "coding", Phase::Failed).await;
        let mut later = None;
        let blocked = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match pools.acquire(&fx.entry("qwen4"), deadline(2000)).await {
                    Err(problem) if problem.status == StatusCode::SERVICE_UNAVAILABLE => {
                        later = Some(problem);
                        break;
                    }
                    Ok(lease) => drop(lease),
                    Err(_) => {}
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(blocked.is_ok() && later.is_some(), "pool never blocked after unconfirmed reap");
        assert_eq!(fixtures::start_pids(fx.control.path(), "qwen4").len(), 1);
        pools.shutdown().await;
    }
}
