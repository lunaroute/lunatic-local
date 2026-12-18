//! Muse Glimmer 1.5 30B, official INT4 export on Intel Xe3.
use anyhow::{Context, Result, ensure};
use gguf::{Gguf, GgufType};

const H: u32 = 6656;
const FF: u32 = 19968;
const Q: u32 = 4096;
const KV: u32 = 256;
const VOCAB: u32 = 202048;
const WINDOW: u32 = 2048;

pub struct GlimmerConfig {
    local: Vec<bool>,
    max_ctx: u32,
}

impl GlimmerConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        ensure!(
            m.get_str("general.architecture") == Some("muse-glimmer"),
            "expected muse-glimmer"
        );
        let key = |k: &str| format!("muse-glimmer.{k}");
        for (k, v) in [
            ("block_count", 52),
            ("embedding_length", H),
            ("feed_forward_length", FF),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("attention.sliding_window", WINDOW),
            ("rope.dimension_count", 128),
            ("vocab_size", VOCAB),
        ] {
            ensure!(m.get_u32(&key(k)) == Some(v), "unsupported Glimmer {k}");
        }
        for (k, v) in [
            ("rope.freq_base_swa", 500000.),
            ("attention.layer_norm_rms_epsilon", 1e-5),
            ("logit_scale", 0.19611613),
            ("final_logit_softcapping", 20.),
        ] {
            ensure!(m.get_f32(&key(k)) == Some(v), "unsupported Glimmer {k}");
        }
        let local = m
            .get_bool_array(&key("attention.sliding_window_pattern"))
            .context("missing window pattern")?;
        ensure!(
            local.len() == 52 && local.iter().filter(|&&b| b).count() == 39,
            "unsupported window pattern"
        );
        let max_ctx = m
            .get_u32(&key("context_length"))
            .context("missing context length")?;
        ensure!(
            max_ctx <= 1_048_576 && g.vocab.tokens.len() == VOCAB as usize,
            "invalid context or vocabulary"
        );
        let check = |name: &str, dims: &[u32]| -> Result<()> {
            let t = g
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("missing {name}"))?;
            let ty = if dims.len() == 1 {
                GgufType::F32
            } else {
                GgufType::Q4K
            };
            ensure!(
                t.ty == Some(ty)
                    && t.dims
                        .iter()
                        .copied()
                        .eq(dims.iter().copied().map(u64::from)),
                "invalid {name}: expected {ty:?} {dims:?}"
            );
            Ok(())
        };
        check("token_embd.weight", &[H, VOCAB])?;
        check("output.weight", &[H, VOCAB])?;
        check("output_norm.weight", &[H])?;
        for i in 0..local.len() {
            for (name, k, n) in [
                ("attn_q", H, Q),
                ("attn_k", H, KV),
                ("attn_v", H, KV),
                ("attn_gate", H, Q),
                ("attn_output", Q, H),
                ("ffn_gate", H, FF),
                ("ffn_up", H, FF),
                ("ffn_down", FF, H),
            ] {
                check(&format!("blk.{i}.{name}.weight"), &[k, n])?;
            }
            for name in [
                "attn_norm",
                "ffn_norm",
                "post_attention_norm",
                "post_ffw_norm",
                "attn_q_norm",
                "attn_k_norm",
            ] {
                check(
                    &format!("blk.{i}.{name}.weight"),
                    &[if matches!(name, "attn_q_norm" | "attn_k_norm") {
                        128
                    } else {
                        H
                    }],
                )?;
            }
        }
        Ok(Self { local, max_ctx })
    }
    pub fn kv_bytes(&self, ctx: u32) -> Result<u64> {
        ensure!(
            ctx > 0 && ctx <= self.max_ctx,
            "invalid Glimmer context length {ctx}"
        );
        Ok(self
            .local
            .iter()
            .map(|&local| u64::from(if local { ctx.min(WINDOW) } else { ctx }) * u64::from(KV) * 4)
            .sum())
    }
}

use sidecar::Sidecar;
use vk::{Buf,Gpu,Item,Pipe,RecordedCmd};

struct Step { pipe: Pipe, push: Vec<u8>, x:u32, y:u32 }

pub struct GlimmerGpu {
    cmd: RecordedCmd,
    _steps: Vec<Step>,
    _weights: Vec<Buf>,
    frame: Buf,
    logits: Buf,
    ctx:u32,
    next:u32,
}

impl GlimmerGpu {
    pub fn new(g:&Gguf,sc:&Sidecar,gpu:&Gpu,ctx:u32)->Result<Self>{
        let cfg=GlimmerConfig::from_gguf(g)?;
        ensure!(gpu.props.vendor_id==0x8086 && gpu.coopmat.supported && gpu.coopmat.f16_m==8 && gpu.required_subgroup_size==Some(32),"Glimmer requires Intel XMX and SIMD32");
        ensure!(!sc.needs_rebuild(g),"stale Glimmer sidecar");
        let need=cfg.kv_bytes(ctx)?+sc.raw_bytes().len() as u64+(64<<20);
        ensure!(need<=gpu.device_local_heap_bytes(),"Glimmer requires {need} bytes on GPU");
        let mut keep=vec![];
        let mut weights=std::collections::HashMap::new();
        for t in &g.tensors {
            let e=sc.tensor(&t.name).context("missing Glimmer weight in sidecar")?;
            ensure!(e.dims==t.dims && e.canonical==quant::Canonical::from_ggml(t.ty.context("invalid GGUF type")?).context("unsupported GGUF type")? && e.codes_len+e.params_len==t.nbytes,"invalid sidecar weight {}",t.name);
            weights.insert(t.name.as_str(),keep.len());
            keep.push(kernels::upload_sidecar_stream(gpu,sc,e.codes_off,sc.codes(e))?);
            if e.params_len!=0 { keep.push(kernels::upload_sidecar_stream(gpu,sc,e.params_off,sc.params(e))?); }
            sc.advise_dontneed(e);
        }
        let frame=gpu.alloc(8)?;
        let logits=gpu.alloc(VOCAB as u64*4)?;
        let alloc=|n:u32|gpu.alloc(n as u64*4);
        let h=alloc(H)?; let x=alloc(H)?; let res=alloc(H)?;
        let q=alloc(Q)?; let k=alloc(KV)?; let v=alloc(KV)?;
        let gate=alloc(FF)?;let up=alloc(FF)?;let tmp=alloc(FF)?;
        let q8=alloc(FF/4)?;let sa=alloc(FF/32)?;
        let mut steps=vec![];
        let mut caches=vec![];
        let weight=|name:&str|&keep[weights[name]];
        let op=|op:u32,groups:u32,pc:[u32;3],bufs:[&Buf;6]|->Result<Step>{
            let [a,b,c,d,e,f]=bufs;
            let pipe=gpu.new_pipe(kernels::GLIMMER_SPV,&[a,b,c,d,e,f,&frame],12,128,&[(0,op)])?;
            Ok(Step{pipe,push:bytemuck::bytes_of(&pc).to_vec(),x:groups,y:1})
        };
        let simple=|id:u32,n:u32,a:&Buf,b:&Buf,c:&Buf|op(id,if matches!(id,1..=3){1}else{n.div_ceil(128)},[n,0,0],[a,b,c,&x,&x,&x]);
        let quant=|src:&Buf,n:u32|simple(4,n,src,&q8,&sa);
        let mv=|name:&str,out:&Buf|->Result<Step>{
            let i=weights[name];
            let e=sc.tensor(name).context("missing matrix")?;
            let n=e.dims[1] as u32; let nb=e.dims[0] as u32/256;
            let pipe=kernels::inkling::pipe_kq_contig_m(gpu,quant::Canonical::Q4K,1,&keep[i],&keep[i+1],&q8,&sa,out)?;
            Ok(Step{pipe,push:bytemuck::bytes_of(&[n,nb]).to_vec(),x:n.div_ceil(8),y:1})
        };
        let emb=weights["token_embd.weight"];
        steps.push(simple(0,H,&keep[emb],&keep[emb+1],&x)?);
        steps.push(simple(1,H,&x,&x,&h)?);
        for (i,&local) in cfg.local.iter().enumerate(){
            let name=|s:&str|format!("blk.{i}.{s}.weight");
            let norm=|s:&str|weight(&name(s));
            let ring=if local{WINDOW.min(ctx)}else{ctx};
            let cache=alloc(ring*KV)?;
            let pc=[Q,ring,u32::from(local)];
            steps.push(simple(2,H,&h,norm("attn_norm"),&x)?);
            steps.push(quant(&x,H)?);
            for (suffix,out) in [("attn_q",&q),("attn_k",&k),("attn_v",&v),("attn_gate",&gate)] {
                steps.push(mv(&name(suffix),out)?);
            }
            steps.push(op(5,34,pc,[&q,&k,&v,norm("attn_q_norm"),&cache,norm("attn_k_norm")])?);
            steps.push(op(6,8,pc,[&q,&gate,&tmp,&x,&cache,&x])?);
            steps.push(quant(&tmp,Q)?);
            steps.push(mv(&name("attn_output"),&res)?);
            steps.push(simple(3,H,&res,norm("post_attention_norm"),&h)?);
            steps.push(simple(2,H,&h,norm("ffn_norm"),&x)?);
            steps.push(quant(&x,H)?);
            steps.push(mv(&name("ffn_gate"),&gate)?);
            steps.push(mv(&name("ffn_up"),&up)?);
            steps.push(simple(7,FF,&gate,&up,&tmp)?);
            steps.push(quant(&tmp,FF)?);
            steps.push(mv(&name("ffn_down"),&res)?);
            steps.push(simple(3,H,&res,norm("post_ffw_norm"),&h)?);
            caches.push(cache);
        }
        steps.push(simple(2,H,&h,weight("output_norm.weight"),&x)?);
        steps.push(quant(&x,H)?);
        steps.push(mv("output.weight",&logits)?);
        steps.push(simple(8,VOCAB,&logits,&x,&x)?);
        let items:Vec<_>=steps.iter().map(|s|Item::Dispatch2(&s.pipe,&s.push,s.x,s.y,true)).collect();
        let cmd=gpu.record_items(&items)?;
        keep.extend(caches);
        keep.extend([h,x,res,q,k,v,gate,up,tmp,q8,sa]);
        Ok(Self{cmd,_steps:steps,_weights:keep,frame,logits,ctx,next:0})
    }

    pub fn step_logits(&mut self,gpu:&Gpu,id:u32,pos:u32)->Result<Vec<f32>>{
        ensure!(id<VOCAB && pos<self.ctx && (pos==0 || pos==self.next),"invalid Glimmer token or position");
        gpu.write_buf(&self.frame,bytemuck::bytes_of(&[pos,id]))?;
        gpu.submit_recorded(&self.cmd)?;
        let mut out=vec![0f32;VOCAB as usize];
        gpu.read_buf(&self.logits,bytemuck::cast_slice_mut(&mut out))?;
        self.next=pos+1;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires Intel Xe3, GLIMMER and sibling QSC"]
    fn glimmer_decode() -> Result<()> {
        let g=Gguf::open(std::path::Path::new(&std::env::var("GLIMMER")?))?;
        let sc=sidecar::Sidecar::open(&g.path.with_extension("qsc"))?;
        let gpu=vk::Gpu::new()?;
        let mut model=GlimmerGpu::new(&g,&sc,&gpu,8192)?;
        for (prompt,expected) in [
            (&[200000,954,7963,323,11698,373][..],&[13796,26,589,7963,323,11698,373,13796][..]),
            (&[200000,1251,20694,50535,23101,1960,257],&[563,5654,23101,21,5475,220,29,600]),
        ] {
            let mut logits=Vec::new();
            for (i,&id) in prompt.iter().enumerate(){logits=model.step_logits(&gpu,id,i as u32)?;}
            let start=std::time::Instant::now();
            let mut got=vec![];
            for i in 0..expected.len(){
                ensure!(logits.len()==VOCAB as usize && logits.iter().all(|v| v.is_finite() && v.abs()<=20.001));
                let id=logits.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap().0 as u32;
                got.push(id);
                logits=model.step_logits(&gpu,id,(prompt.len()+i) as u32)?;
            }
            eprintln!("decode: {:.2} tok/s",got.len() as f64/start.elapsed().as_secs_f64());
            assert_eq!(got,expected);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires GLIMMER pointing at official INT4 Q4_K GGUF"]
    fn glimmer_layout() -> anyhow::Result<()> {
        let mut g = gguf::Gguf::open(std::path::Path::new(&std::env::var("GLIMMER")?))?;
        let cfg = GlimmerConfig::from_gguf(&g)?;
        assert_eq!(cfg.kv_bytes(8192)?, 182 * 1024 * 1024);
        assert_eq!(cfg.kv_bytes(1024)?, 52 * 1024 * 1024);
        assert!(cfg.kv_bytes(0).is_err());
        assert!(cfg.kv_bytes(1_048_577).is_err());
        g.tensors[0].dims[0] += 1;
        assert!(GlimmerConfig::from_gguf(&g).is_err());
        Ok(())
    }
}
