fn main() -> anyhow::Result<()> {
    let gpu = vk::Gpu::new()?;
    println!("{}", gpu.info());
    Ok(())
}
