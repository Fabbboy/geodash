#![recursion_limit = "256"]
use std::{sync::Arc, time::Duration};

use anyhow::Ok;
use burn::{
    backend::Wgpu,
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    prelude::Backend,
    tensor::Tensor,
};
use image::RgbaImage;
use screenshots::Screen;
use serde::Deserialize;
use tokio::{
    fs::File,
    sync::{
        mpsc::{self, Sender},
        watch,
    },
    time::sleep,
};
use typed_builder::TypedBuilder;
use wide::f32x8;

const LEVEL_DURATION: Duration = Duration::from_secs(89);
const STEP_AT: Duration = Duration::from_millis(200);
const NUM_FRAMES: usize = LEVEL_DURATION.as_millis() as usize / STEP_AT.as_millis() as usize; // 178

const INPUT_SIZE: usize = NUM_FRAMES;
const HIDDEN_SIZE: usize = 64; // 64
const OUTPUT_SIZE: usize = Action::JumpExtraLong as usize + 1; // 4

const TEMPLATE_PATH: &str = "cutout.png";
const REGION_PATH: &str = "region.json";

#[derive(Deserialize, Debug)]
struct Region {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

#[repr(u8)]
enum Action {
    Stay,
    Jump,
    JumpLong,
    JumpExtraLong,
}

struct Frame {
    image: RgbaImage,
    frame_id: u64,
}

fn mse(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());

    let len = a.len();
    let mut sum = f32x8::splat(0.0);

    let chunks = len / 8;
    for i in 0..chunks {
        let offset = i * 8;
        let va = f32x8::from([
            a[offset] as f32,
            a[offset + 1] as f32,
            a[offset + 2] as f32,
            a[offset + 3] as f32,
            a[offset + 4] as f32,
            a[offset + 5] as f32,
            a[offset + 6] as f32,
            a[offset + 7] as f32,
        ]);
        let vb = f32x8::from([
            b[offset] as f32,
            b[offset + 1] as f32,
            b[offset + 2] as f32,
            b[offset + 3] as f32,
            b[offset + 4] as f32,
            b[offset + 5] as f32,
            b[offset + 6] as f32,
            b[offset + 7] as f32,
        ]);
        let diff = va - vb;
        sum += diff * diff;
    }

    let mut total = sum.reduce_add();
    for i in (chunks * 8)..len {
        let diff = a[i] as f32 - b[i] as f32;
        total += diff * diff;
    }
    (total / (len as f32)) as f64
}

async fn capture_service(
    tx: Sender<Frame>,
    config: Arc<GeoDashTemplate>,
    mut shutdown: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let mut id = 0;
    let region = &config.region;
    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    println!("capture_service shutting down");
                    return Ok(());
                }
            }
            _ = async {
                let screen = Screen::from_point(region.x as i32, region.y as i32)?;
                let image = screen.capture_area(
                    region.x as i32,
                    region.y as i32,
                    region.width as u32,
                    region.height as u32,
                )?;
                let image = RgbaImage::from_raw(region.width as u32, region.height as u32, image.into_raw()).unwrap();
                tx.send(Frame { image, frame_id: id }).await.ok();
                id += 1;
                sleep(STEP_AT).await;
                Ok::<_>(())
            } => {}
        }
    }
}

async fn compare_service(
    mut rx: mpsc::Receiver<Frame>,
    template: Arc<GeoDashTemplate>,
    mut shutdown: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    println!("compare_service shutting down");
                    break;
                }
            }
            maybe_frame = rx.recv() => {
                if let Some(frame) = maybe_frame {
                    let error = mse(&frame.image.as_raw(), &template.template.as_raw());
                    println!("Frame ID: {}, MSE: {}", frame.frame_id, error);
                } else {
                    break;
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
struct GeoDashTemplate {
    template: RgbaImage,
    region: Region,
}

impl GeoDashTemplate {
    async fn new() -> anyhow::Result<Self> {
        let template = image::open(TEMPLATE_PATH)?.to_rgba8();

        let region_reader = File::open(REGION_PATH).await?;
        let region: Region = serde_json::from_reader(region_reader.into_std().await)?;

        Ok(Self { template, region })
    }
}

#[derive(Debug, TypedBuilder)]
pub struct GeoDashModelConfig {
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
}

impl GeoDashModelConfig {
    fn init<B>(&self, device: &B::Device) -> GeoDashModel<B>
    where
        B: Backend,
    {
        let linear_in = LinearConfig::new(self.input_size, self.hidden_size).init(device);
        let linear_hidden = LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let linear_out = LinearConfig::new(self.hidden_size, self.output_size).init(device);

        GeoDashModel {
            linear_in,
            linear_hidden,
            linear_out,
            relu: Relu,
        }
    }
}

#[derive(Module, Debug)]
struct GeoDashModel<B: Backend = Wgpu> {
    linear_in: Linear<B>,
    linear_hidden: Linear<B>,
    linear_out: Linear<B>,
    relu: Relu,
}

impl<B: Backend> GeoDashModel<B> {
    fn forward<const D: usize>(&self, input: Tensor<B, D>) -> Tensor<B, D> {
        let x1 = self.linear_in.forward(input);
        let x2 = self.relu.forward(x1);
        let x3 = self.linear_hidden.forward(x2);
        let x4 = self.relu.forward(x3);
        let output = self.linear_out.forward(x4);
        output
    }
}

type Gpu = Wgpu;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = GeoDashModelConfig::builder()
        .input_size(INPUT_SIZE)
        .hidden_size(HIDDEN_SIZE)
        .output_size(OUTPUT_SIZE)
        .build();

    let device = Default::default();
    let model: GeoDashModel<Gpu> = config.init(&device);

    let template = Arc::new(GeoDashTemplate::new().await?);

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let (tx, rx) = mpsc::channel(100);
    let capture = tokio::spawn(capture_service(tx, template.clone(), shutdown_rx.clone()));
    let compare = tokio::spawn(compare_service(rx, template.clone(), shutdown_rx));

    tokio::signal::ctrl_c().await?;
    println!("Ctrl+C received, sending shutdown");
    let _ = shutdown_tx.send(true);

    capture.await??;
    compare.await??;

    Ok(())
}
