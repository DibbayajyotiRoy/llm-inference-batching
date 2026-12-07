//! Assignment step 3: Candle CUDA FP16 smoke test. Needs a CUDA GPU: `cargo test --release --test gpu_fp16`.
use candle_core::{DType, Device, Tensor};

#[test]
fn fp16_matmul_1024_on_gpu() -> candle_core::Result<()> {
    let dev = Device::new_cuda(0)?;
    let a = Tensor::ones((1024, 1024), DType::F16, &dev)?;
    let c = a.matmul(&a)?;
    dev.synchronize()?;
    let v: Vec<f32> = c.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    assert!(v.iter().all(|&x| x == 1024.0), "wrong result: {}", v[0]);
    Ok(())
}

#[test]
fn mismatched_shapes_error_not_panic() -> candle_core::Result<()> {
    let dev = Device::new_cuda(0)?;
    let a = Tensor::ones((4, 3), DType::F16, &dev)?;
    assert!(a.matmul(&a).is_err(), "4x3 @ 4x3 must be rejected");
    Ok(())
}
