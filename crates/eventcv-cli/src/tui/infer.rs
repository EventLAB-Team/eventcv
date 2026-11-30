//! An exported ONNX network run over the events on screen: detections and keypoints drawn over the
//! view, depth in place of it.
//!
//! A graph says what it needs in an `eventcv` metadata entry (JSON) written by its export script:
//! the task, the representation and its window, the sensor size it was exported for, and how to
//! read the outputs. Inference runs on its own thread, fed the events new since the last refresh
//! and handing back its latest result, so a slow network lowers its own rate and never the
//! screen's.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use eventcv_core::model::Model;
use eventcv_core::representation::{EventFrame, EventFrameData};
use eventcv_core::viz::{render_frame, Colormap, Rgb8Image};
use eventcv_core::EventStream;
use ndarray::{ArrayD, IxDyn};
use serde_json::Value;

/// Box colours by class index, cycled; picked to stand out on both the raw view and the colormaps.
const PALETTE: [[u8; 3]; 7] = [
    [255, 90, 90],
    [255, 200, 60],
    [80, 220, 120],
    [80, 180, 255],
    [200, 120, 255],
    [255, 140, 220],
    [240, 240, 240],
];
const KEYPOINT: [u8; 3] = [60, 255, 120];

/// The graphs `m` cycles through, and the one running.
#[derive(Default)]
pub(super) struct Models {
    paths: Vec<PathBuf>,
    current: Option<usize>,
    pub running: Option<Inference>,
}

impl Models {
    /// `--model`, else `$EVENTCV_MODELS`, else `$EVENTCV_CACHE/models` if it exists: a directory of
    /// `.onnx` files to cycle through, or one file, which also starts running and brings its
    /// siblings into the cycle.
    pub fn new(path: Option<&Path>, sensor: (usize, usize)) -> Result<Self, String> {
        let from_env = std::env::var_os("EVENTCV_MODELS").map(PathBuf::from);
        let cached = Some(cache_root().join("models")).filter(|dir| dir.is_dir());
        let Some(path) = path.map(Path::to_path_buf).or(from_env).or(cached) else {
            return Ok(Self::default());
        };
        let dir = if path.is_dir() {
            path.clone()
        } else if path.is_file() {
            path.parent().map_or_else(|| ".".into(), Path::to_path_buf)
        } else {
            return Err(format!("{}: no such model or folder", path.display()));
        };
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map_err(|error| format!("{}: {error}", dir.display()))?
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|entry| entry.extension().is_some_and(|ext| ext == "onnx"))
            .collect();
        paths.sort();
        let mut models = Self {
            current: paths.iter().position(|entry| *entry == path),
            paths,
            running: None,
        };
        if let Some(index) = models.current {
            models.running = Some(Inference::start(&models.paths[index], sensor));
        }
        Ok(models)
    }

    pub fn available(&self) -> bool {
        !self.paths.is_empty()
    }

    /// Off → each model in turn → off.
    pub fn cycle(&mut self, sensor: (usize, usize)) {
        self.current = match self.current {
            None if self.available() => Some(0),
            Some(index) if index + 1 < self.paths.len() => Some(index + 1),
            _ => None,
        };
        // Dropping the old runner hangs up its channel, which ends its thread after the current run.
        self.running = self
            .current
            .map(|index| Inference::start(&self.paths[index], sensor));
    }

    pub fn feed(&mut self, fresh: &EventStream) {
        if let Some(running) = &mut self.running {
            running.poll();
            if !fresh.is_empty() {
                let _ = running.feed.send(Feed::Events(fresh.clone()));
            }
        }
    }

    /// Forgets the events seen so far and any recurrent state — after a seek or a change of view.
    pub fn reset(&mut self) {
        if let Some(running) = &mut self.running {
            let _ = running.feed.send(Feed::Reset);
            running.output = None;
        }
    }

    /// Draws the latest result over `image`, or replaces it with a depth map.
    pub fn decorate(&self, image: &mut Rgb8Image) {
        if let Some(Inference {
            output: Some(output),
            sensor,
            ..
        }) = &self.running
        {
            output.found.decorate(image, *sensor);
        }
    }
}

/// One graph loading or running on its own thread.
pub(super) struct Inference {
    pub name: String,
    pub state: State,
    pub output: Option<Output>,
    sensor: (usize, usize),
    feed: Sender<Feed>,
    updates: Receiver<Update>,
}

pub(super) enum State {
    Loading,
    Running,
    Failed(String),
}

enum Feed {
    Events(EventStream),
    Reset,
}

enum Update {
    Loaded,
    Output(Output),
    Failed(String),
}

pub(super) struct Output {
    pub found: Found,
    pub latency: Duration,
}

pub(super) enum Found {
    /// `(x1, y1, x2, y2)` in sensor pixels, score and label.
    Boxes(Vec<([f32; 4], f32, String, usize)>),
    /// `(x, y)` in sensor pixels, strongest first.
    Points(Vec<(usize, usize)>),
    Depth(Rgb8Image),
    /// Masks on a `grid` (width, height) over the sensor, strongest first.
    Segments {
        grid: (usize, usize),
        masks: Vec<Vec<bool>>,
    },
}

impl Found {
    fn decorate(&self, image: &mut Rgb8Image, sensor: (usize, usize)) {
        let scale = image.width as f32 / sensor.0 as f32;
        match self {
            Self::Boxes(boxes) => {
                let thickness = (image.width / 320).max(2);
                for (corners, _, _, class) in boxes {
                    let [x1, y1, x2, y2] = corners.map(|value| (value * scale).max(0.0) as usize);
                    outline(
                        image,
                        (x1, y1, x2, y2),
                        thickness,
                        PALETTE[class % PALETTE.len()],
                    );
                }
            }
            Self::Points(points) => {
                let radius = (image.width / 400).max(1);
                for &(x, y) in points {
                    let (x, y) = ((x as f32 * scale) as usize, (y as f32 * scale) as usize);
                    fill(
                        image,
                        (x.saturating_sub(radius), y.saturating_sub(radius)),
                        (x + radius, y + radius),
                        KEYPOINT,
                    );
                }
            }
            Self::Depth(depth) => *image = depth.clone(),
            Self::Segments {
                grid: (w, h),
                masks,
            } => {
                // Which mask owns each grid cell (the strongest, as they come in order), then one pass
                // over the image rather than one per mask.
                let mut owner = vec![usize::MAX; w * h];
                for (index, mask) in masks.iter().enumerate() {
                    for (cell, _) in mask.iter().enumerate().filter(|(_, &inside)| inside) {
                        if owner[cell] == usize::MAX {
                            owner[cell] = index;
                        }
                    }
                }
                for y in 0..image.height {
                    let row = (y * h / image.height) * w;
                    for x in 0..image.width {
                        let index = owner[row + x * w / image.width];
                        if index != usize::MAX {
                            let colour = PALETTE[index % PALETTE.len()];
                            let offset = 3 * (y * image.width + x);
                            for (channel, &tint) in colour.iter().enumerate() {
                                let value = &mut image.pixels[offset + channel];
                                *value = ((u16::from(*value) * 2 + u16::from(tint) * 3) / 5) as u8;
                            }
                        }
                    }
                }
            }
        }
    }

    /// What the side panel says was found.
    pub fn summary(&self) -> String {
        match self {
            Self::Boxes(boxes) if boxes.is_empty() => "nothing".into(),
            Self::Boxes(boxes) => {
                let mut counts: Vec<(&str, usize)> = Vec::new();
                for (_, _, label, _) in boxes {
                    match counts.iter_mut().find(|(seen, _)| seen == label) {
                        Some((_, count)) => *count += 1,
                        None => counts.push((label, 1)),
                    }
                }
                let parts: Vec<String> = counts
                    .iter()
                    .map(|(label, count)| format!("{count} {label}"))
                    .collect();
                parts.join(" · ")
            }
            Self::Points(points) => format!("{} keypoints", points.len()),
            Self::Depth(depth) => format!("depth {}×{}", depth.width, depth.height),
            Self::Segments { masks, .. } => format!("{} segments", masks.len()),
        }
    }
}

impl Inference {
    fn start(path: &Path, sensor: (usize, usize)) -> Self {
        let (feed, feeds) = mpsc::channel();
        let (updates_tx, updates) = mpsc::channel();
        let name = path.file_stem().map_or_else(
            || path.display().to_string(),
            |stem| stem.to_string_lossy().into_owned(),
        );
        let path = path.to_path_buf();
        locate_runtime();
        let spawned = std::thread::Builder::new()
            .name("eventcv-infer".into())
            .spawn(move || work(&path, sensor, &feeds, &updates_tx));
        let state = match spawned {
            Ok(_) => State::Loading,
            Err(error) => State::Failed(format!("could not start inference: {error}")),
        };
        Self {
            name,
            state,
            output: None,
            sensor,
            feed,
            updates,
        }
    }

    /// Takes whatever the thread has finished since the last look; only the newest output is kept.
    fn poll(&mut self) {
        for update in self.updates.try_iter() {
            match update {
                Update::Loaded => self.state = State::Running,
                Update::Output(output) => self.output = Some(output),
                Update::Failed(message) => self.state = State::Failed(message),
            }
        }
    }
}

/// The inference thread: load, then run once per batch of everything queued since the last run.
fn work(path: &Path, sensor: (usize, usize), feeds: &Receiver<Feed>, updates: &Sender<Update>) {
    let mut session = match Session::open(path, sensor) {
        Ok(session) => session,
        Err(message) => {
            let _ = updates.send(Update::Failed(message));
            return;
        }
    };
    let _ = updates.send(Update::Loaded);
    let mut history = History::default();
    // A time-windowed graph steps through whole windows, never overlapping ones, as it was trained:
    // a recurrent one carries its state from each window to the next.
    let mut last_end = i64::MIN;
    while let Ok(first) = feeds.recv() {
        for feed in std::iter::once(first).chain(feeds.try_iter()) {
            match feed {
                Feed::Events(events) => history.extend(&events, session.keep),
                Feed::Reset => {
                    history.events.clear();
                    session.reset();
                    last_end = i64::MIN;
                }
            }
        }
        let Some(newest) = history.events.back().map(|event| event.t_us) else {
            continue;
        };
        if newest < last_end.saturating_add(session.keep.1) {
            continue;
        }
        last_end = newest;
        let started = Instant::now();
        let update = match session.infer(&history.events) {
            Ok(found) => Update::Output(Output {
                found,
                latency: started.elapsed(),
            }),
            Err(message) => Update::Failed(message),
        };
        if updates.send(update).is_err() {
            return;
        }
    }
}

#[derive(Clone, Copy)]
struct Event {
    t_us: i64,
    x: u16,
    y: u16,
    on: bool,
}

/// The most recent events, as many as the representation can reach back to.
#[derive(Default)]
struct History {
    events: VecDeque<Event>,
}

impl History {
    fn extend(&mut self, stream: &EventStream, (count, span_us): (usize, i64)) {
        let to_us = stream.timestamp_scale_ms() * 1000.0;
        let columns = stream
            .xs()
            .iter()
            .zip(stream.ys())
            .zip(stream.ts())
            .zip(stream.ps());
        self.events
            .extend(columns.map(|(((&x, &y), &t), &on)| Event {
                t_us: (t as f64 * to_us) as i64,
                x,
                y,
                on,
            }));
        let newest = self.events.back().map_or(0, |event| event.t_us);
        // Dropped only once it is outside both the count and the time the encoder reads.
        while self.events.len() > count
            && self
                .events
                .front()
                .is_some_and(|event| event.t_us <= newest - span_us)
        {
            self.events.pop_front();
        }
    }
}

/// How a graph wants its events, from its `repr` metadata.
enum Encoding {
    /// Per-polarity counts in `downscale`² bins over `window_us`, as `min(count, clip) / clip`.
    Histogram {
        window_us: i64,
        downscale: usize,
        clip: f32,
    },
    /// Per pixel over `window_us`, the latest event's `(p, 1 - t_norm, 1 - p)` (Depth AnyEvent).
    Tencode { window_us: i64 },
    /// SuperEvent's event-count multi-channel time surface: windows of the last `counts[i]` events.
    Mcts { counts: Vec<usize> },
    /// ReYOLOv8's VTEI on a `grid`: `window_us` cut into `bins` equal time bins, each cell the
    /// polarity (±1) of its last event in the bin, zeroed below `min_count` events (a noise gate).
    Vtei {
        window_us: i64,
        bins: usize,
        grid: (usize, usize),
        min_count: u16,
    },
    /// A `bins`-bin voxel grid on a `grid`: each event adds its polarity (±1) to the two bins either
    /// side of its normalised time, weighted by distance (bilinear); channel 0 is the newest bin.
    Voxel {
        window_us: i64,
        bins: usize,
        grid: (usize, usize),
    },
}

enum Head {
    Detect {
        labels: Vec<String>,
        conf: f32,
        /// IoU above which a weaker box of the same class is dropped, for graphs without NMS.
        nms: Option<f32>,
    },
    Keypoints {
        threshold: f32,
        top_k: usize,
    },
    /// `reg_factor` when the graph predicts normalised log depth.
    Depth {
        log: Option<f32>,
    },
    /// One mask per prompt, kept when SAM rates it at least `min_quality`, its prompt sits on at
    /// least `min_activity` × the mean activity, it covers at most `max_area` of the frame, and it
    /// overlaps no stronger kept mask by more than `nms` IoU.
    Segment {
        min_quality: f32,
        min_activity: f32,
        max_area: f32,
        nms: f32,
    },
}

struct Session {
    model: Model,
    encoding: Encoding,
    head: Head,
    sensor: (usize, usize),
    input: (String, Vec<usize>),
    /// Recurrent graphs' `state_*` inputs, fed back from their `state_*_out` outputs.
    states: Vec<(String, ArrayD<f32>)>,
    /// How many events and how much time the encoder reads back.
    keep: (usize, i64),
}

impl Session {
    fn open(path: &Path, sensor: (usize, usize)) -> Result<Self, String> {
        let name = path.display();
        let text = path
            .to_str()
            .ok_or_else(|| format!("{name}: not a UTF-8 path"))?;
        // A plain CPU load is quick, and the graph's metadata decides whether CoreML may have it.
        let mut model = Model::load(text).map_err(|error| error.to_string())?;
        let contract: Value = model
            .metadata("eventcv")
            .ok_or_else(|| {
                format!("{name} has no `eventcv` metadata; export it with an eventcv export script")
            })
            .and_then(|json| {
                serde_json::from_str(&json).map_err(|error| format!("{name}: {error}"))
            })?;
        if cfg!(target_vendor = "apple") && contract["accelerate"].as_bool() != Some(false) {
            model = Model::load_accelerated(text, &coreml_cache())
                .map_err(|error| error.to_string())?;
        }
        let missing = |what: &str| format!("{name}: the eventcv metadata has no usable {what}");
        let number = |value: &Value, what: &str| value.as_f64().ok_or_else(|| missing(what));

        let exported = (
            number(&contract["sensor"][0], "sensor")? as usize,
            number(&contract["sensor"][1], "sensor")? as usize,
        );
        if exported != sensor {
            return Err(format!(
                "{name} was exported for {}×{} and this source is {}×{}; re-export it with --sensor {} {}",
                exported.0, exported.1, sensor.0, sensor.1, sensor.0, sensor.1
            ));
        }
        let repr = &contract["repr"];
        let window_us =
            || Ok::<_, String>((number(&repr["window_ms"], "repr.window_ms")? * 1000.0) as i64);
        let encoding = match repr["kind"].as_str() {
            Some("histogram") => Encoding::Histogram {
                window_us: window_us()?,
                downscale: number(&repr["downscale"], "repr.downscale")? as usize,
                clip: number(&repr["clip_count"], "repr.clip_count")? as f32,
            },
            Some("tencode") => Encoding::Tencode {
                window_us: window_us()?,
            },
            Some("mcts") => Encoding::Mcts {
                counts: repr["events_per_px"]
                    .as_array()
                    .ok_or_else(|| missing("repr.events_per_px"))?
                    .iter()
                    .map(|share| {
                        Ok(
                            (number(share, "repr.events_per_px")? * (sensor.0 * sensor.1) as f64)
                                .ceil() as usize,
                        )
                    })
                    .collect::<Result<_, String>>()?,
            },
            Some("vtei") => Encoding::Vtei {
                window_us: window_us()?,
                bins: number(&repr["bins"], "repr.bins")? as usize,
                grid: (
                    number(&repr["grid"][0], "repr.grid")? as usize,
                    number(&repr["grid"][1], "repr.grid")? as usize,
                ),
                min_count: repr["min_count"].as_u64().unwrap_or(1) as u16,
            },
            Some("voxel") => Encoding::Voxel {
                window_us: window_us()?,
                bins: number(&repr["bins"], "repr.bins")? as usize,
                grid: (
                    number(&repr["grid"][0], "repr.grid")? as usize,
                    number(&repr["grid"][1], "repr.grid")? as usize,
                ),
            },
            _ => return Err(missing("repr.kind")),
        };
        let head = match contract["task"].as_str() {
            Some("detect") => Head::Detect {
                labels: contract["labels"]
                    .as_array()
                    .map(|labels| {
                        labels
                            .iter()
                            .map(|label| label.as_str().unwrap_or("?").to_owned())
                            .collect()
                    })
                    .unwrap_or_default(),
                conf: contract["conf"].as_f64().unwrap_or(0.25) as f32,
                nms: contract["nms_iou"].as_f64().map(|iou| iou as f32),
            },
            Some("keypoints") => Head::Keypoints {
                threshold: number(&contract["detection_threshold"], "detection_threshold")? as f32,
                top_k: number(&contract["top_k"], "top_k")? as usize,
            },
            Some("depth") => Head::Depth {
                log: (contract["trainer"]["use_logdepth"].as_bool() == Some(true)).then(|| {
                    contract["trainer"]["reg_factor"]
                        .as_f64()
                        .unwrap_or(3.70378) as f32
                }),
            },
            Some("segment") => Head::Segment {
                min_quality: contract["min_quality"].as_f64().unwrap_or(0.75) as f32,
                min_activity: contract["min_activity"].as_f64().unwrap_or(2.0) as f32,
                max_area: contract["max_area"].as_f64().unwrap_or(0.4) as f32,
                nms: contract["nms_iou"].as_f64().unwrap_or(0.6) as f32,
            },
            _ => return Err(missing("task")),
        };
        let keep = match &encoding {
            Encoding::Histogram { window_us, .. }
            | Encoding::Tencode { window_us }
            | Encoding::Vtei { window_us, .. }
            | Encoding::Voxel { window_us, .. } => (0, *window_us),
            Encoding::Mcts { counts } => (counts.iter().copied().max().unwrap_or(0), 0),
        };
        let shape = |dims: &[i64]| {
            dims.iter()
                .map(|&dim| dim.max(1) as usize)
                .collect::<Vec<_>>()
        };
        let first = model.inputs().first().ok_or_else(|| missing("input"))?;
        let input = (first.name.clone(), shape(&first.shape));
        let states = model.inputs()[1..]
            .iter()
            .map(|port| (port.name.clone(), ArrayD::zeros(IxDyn(&shape(&port.shape)))))
            .collect();
        Ok(Self {
            model,
            encoding,
            head,
            sensor,
            input,
            states,
            keep,
        })
    }

    fn reset(&mut self) {
        for (_, state) in &mut self.states {
            state.fill(0.0);
        }
    }

    fn infer(&mut self, events: &VecDeque<Event>) -> Result<Found, String> {
        let (name, shape) = &self.input;
        let data = encode(&self.encoding, events, self.sensor);
        let input = ArrayD::from_shape_vec(IxDyn(shape), data)
            .map_err(|_| format!("the encoder does not fill the graph's input {shape:?}"))?;
        let mut inputs = vec![(name.clone(), input)];
        inputs.extend(self.states.iter().cloned());
        let mut outputs = self
            .model
            .run_named(inputs)
            .map_err(|error| error.to_string())?;
        for (name, state) in &mut self.states {
            let fed_back = format!("{name}_out");
            if let Some(position) = outputs.iter().position(|(output, _)| *output == fed_back) {
                *state = outputs.swap_remove(position).1;
            }
        }
        if outputs.is_empty() {
            return Err("the graph produced no output".into());
        }
        Ok(self.decode(outputs.into_iter().map(|(_, array)| array).collect()))
    }

    /// `outputs` are the graph's non-state outputs in declared order; most heads read only the first.
    fn decode(&self, mut outputs: Vec<ArrayD<f32>>) -> Found {
        if let Head::Segment {
            min_quality,
            min_activity,
            max_area,
            nms,
        } = self.head
        {
            return segments(&outputs, min_quality, min_activity, max_area, nms);
        }
        let output = outputs.swap_remove(0);
        match &self.head {
            Head::Detect { labels, conf, nms } => {
                let mut rows: Vec<[f32; 6]> = output
                    .as_slice()
                    .unwrap_or_default()
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .filter(|&&[.., score, _]| score > *conf)
                    .copied()
                    .collect();
                if let Some(threshold) = nms {
                    rows = suppress(rows, *threshold);
                }
                Found::Boxes(
                    rows.into_iter()
                        .map(|[x1, y1, x2, y2, score, class]| {
                            let class = class.max(0.0) as usize;
                            let label = labels
                                .get(class)
                                .cloned()
                                .unwrap_or_else(|| class.to_string());
                            ([x1, y1, x2, y2], score, label, class)
                        })
                        .collect(),
                )
            }
            Head::Keypoints { threshold, top_k } => {
                let width = output.shape().last().copied().unwrap_or(1);
                let mut found: Vec<(f32, usize)> = output
                    .iter()
                    .enumerate()
                    .filter(|(_, &score)| score > *threshold)
                    .map(|(index, &score)| (score, index))
                    .collect();
                found.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                found.truncate(*top_k);
                Found::Points(
                    found
                        .into_iter()
                        .map(|(_, index)| (index % width, index / width))
                        .collect(),
                )
            }
            Head::Depth { log } => {
                let (height, width) = match output.shape() {
                    [.., height, width] => (*height, *width),
                    _ => (0, 0),
                };
                // Shown as inverse depth, near bright, stretched to each frame's own range: the
                // relative checkpoints are only defined up to scale and shift anyway.
                let near: Vec<f32> = output
                    .iter()
                    .map(|&value| {
                        let depth = log.map_or(value, |reg| (reg * (value - 1.0)).exp());
                        1.0 / depth.max(1e-6)
                    })
                    .collect();
                match EventFrame::intensity(EventFrameData::F32(near), width, height) {
                    Ok(frame) => Found::Depth(render_frame(&frame, Colormap::Turbo, true)),
                    Err(_) => Found::Boxes(Vec::new()),
                }
            }
            Head::Segment { .. } => unreachable!("decoded above"),
        }
    }
}

/// The masks worth showing from a segmenter's `(masks, quality, activity)` outputs, strongest first.
fn segments(
    outputs: &[ArrayD<f32>],
    min_quality: f32,
    min_activity: f32,
    max_area: f32,
    nms: f32,
) -> Found {
    let empty = Found::Segments {
        grid: (1, 1),
        masks: Vec::new(),
    };
    let [masks, quality, activity] = outputs else {
        return empty;
    };
    let (Some(masks), Some(quality), Some(activity), &[_, h, w]) = (
        masks.as_slice(),
        quality.as_slice(),
        activity.as_slice(),
        masks.shape(),
    ) else {
        return empty;
    };
    let plane = h * w;
    let mut order: Vec<usize> = (0..quality.len())
        .filter(|&i| quality[i] > min_quality && activity[i] > min_activity)
        .collect();
    order.sort_unstable_by(|&a, &b| quality[b].total_cmp(&quality[a]));
    let mut kept: Vec<Vec<bool>> = Vec::new();
    for index in order {
        let mask: Vec<bool> = masks[index * plane..(index + 1) * plane]
            .iter()
            .map(|&logit| logit > 0.0)
            .collect();
        let area = mask.iter().filter(|&&inside| inside).count();
        if area == 0 || area as f32 > max_area * plane as f32 {
            continue;
        }
        let overlaps = kept.iter().any(|other| {
            let both = mask.iter().zip(other).filter(|(a, b)| **a && **b).count();
            let either = mask.iter().zip(other).filter(|(a, b)| **a || **b).count();
            both as f32 > nms * either as f32
        });
        if !overlaps {
            kept.push(mask);
        }
    }
    Found::Segments {
        grid: (w, h),
        masks: kept,
    }
}

/// The graph's input, `C × H × W` in row-major order, from the newest events back.
fn encode(
    encoding: &Encoding,
    events: &VecDeque<Event>,
    (width, height): (usize, usize),
) -> Vec<f32> {
    let newest = events.back().map_or(0, |event| event.t_us);
    match *encoding {
        Encoding::Histogram {
            window_us,
            downscale,
            clip,
        } => {
            let (w, h) = (width / downscale, height / downscale);
            let mut counts = vec![0_u16; 2 * w * h];
            for event in events
                .iter()
                .rev()
                .take_while(|event| event.t_us > newest - window_us)
            {
                let (x, y) = (
                    usize::from(event.x) / downscale,
                    usize::from(event.y) / downscale,
                );
                if x < w && y < h {
                    let count = &mut counts[usize::from(!event.on) * w * h + y * w + x];
                    *count = count.saturating_add(1);
                }
            }
            counts
                .iter()
                .map(|&count| f32::from(count).min(clip) / clip)
                .collect()
        }
        Encoding::Tencode { window_us } => {
            let plane = width * height;
            let mut values = vec![0.0; 3 * plane];
            let first = events.partition_point(|event| event.t_us <= newest - window_us);
            let Some(start) = events.get(first).map(|event| event.t_us) else {
                return values;
            };
            let span = (newest - start).max(1) as f32;
            // Oldest to newest, so the latest event at a pixel is the one left standing.
            for event in events.range(first..) {
                let index = usize::from(event.y) * width + usize::from(event.x);
                if index < plane {
                    let on = f32::from(u8::from(event.on));
                    values[index] = on;
                    values[plane + index] = 1.0 - (event.t_us - start) as f32 / span;
                    values[2 * plane + index] = 1.0 - on;
                }
            }
            values
        }
        Encoding::Vtei {
            window_us,
            bins,
            grid: (w, h),
            min_count,
        } => {
            let plane = w * h;
            let mut values = vec![0.0; bins * plane];
            let mut counts = vec![0_u16; bins * plane];
            let first = events.partition_point(|event| event.t_us <= newest - window_us);
            let Some(start) = events.get(first).map(|event| event.t_us) else {
                return values;
            };
            let span = (newest - start).max(1) as f64;
            for event in events.range(first..) {
                let (x, y) = (
                    usize::from(event.x) * w / width,
                    usize::from(event.y) * h / height,
                );
                if x < w && y < h {
                    let bin = ((event.t_us - start) as f64 / span * bins as f64) as usize;
                    let index = bin.min(bins - 1) * plane + y * w + x;
                    values[index] = if event.on { 1.0 } else { -1.0 };
                    counts[index] = counts[index].saturating_add(1);
                }
            }
            for (value, &count) in values.iter_mut().zip(&counts) {
                if count < min_count {
                    *value = 0.0;
                }
            }
            values
        }
        Encoding::Voxel {
            window_us,
            bins,
            grid: (w, h),
        } => {
            let plane = w * h;
            let mut values = vec![0.0_f32; bins * plane];
            let first = events.partition_point(|event| event.t_us <= newest - window_us);
            let Some(start) = events.get(first).map(|event| event.t_us) else {
                return values;
            };
            let span = (newest - start).max(1) as f32;
            let last = bins - 1;
            for event in events.range(first..) {
                let (x, y) = (
                    usize::from(event.x) * w / width,
                    usize::from(event.y) * h / height,
                );
                if x < w && y < h {
                    let at = (event.t_us - start) as f32 / span * last as f32;
                    let lower = (at as usize).min(last);
                    let weight = at - lower as f32;
                    let polarity = if event.on { 1.0 } else { -1.0 };
                    // Bin `b` in time is channel `last - b`: the newest comes first.
                    values[(last - lower) * plane + y * w + x] += polarity * (1.0 - weight);
                    values[(last - (lower + 1).min(last)) * plane + y * w + x] += polarity * weight;
                }
            }
            values
        }
        Encoding::Mcts { ref counts } => {
            let plane = width * height;
            let mut values = vec![0.0; 2 * counts.len() * plane];
            let deepest = counts.iter().copied().max().unwrap_or(0).min(events.len());
            // The windows are nested, so one pass finds each pixel's latest event for all of them.
            let mut latest = vec![i64::MIN; 2 * plane];
            for event in events.range(events.len() - deepest..) {
                let index = usize::from(event.y) * width + usize::from(event.x);
                if index < plane {
                    latest[usize::from(event.on) * plane + index] = event.t_us;
                }
            }
            for (window, &count) in counts.iter().enumerate() {
                let oldest = events[events.len() - count.min(events.len())].t_us;
                let span = (newest - oldest) as f32;
                if span <= 0.0 {
                    continue;
                }
                for polarity in 0..2 {
                    let channel = &mut values[(2 * window + polarity) * plane..][..plane];
                    let stamps = &latest[polarity * plane..][..plane];
                    for (value, &stamp) in channel.iter_mut().zip(stamps) {
                        // Strictly after the window's oldest event, as SuperEvent's generator.
                        if stamp > oldest {
                            *value = (stamp - oldest) as f32 / span;
                        }
                    }
                }
            }
            values
        }
    }
}

/// Greedy non-maximum suppression: strongest first, dropping a box that overlaps a kept one of its
/// class by more than `threshold` IoU.
fn suppress(mut rows: Vec<[f32; 6]>, threshold: f32) -> Vec<[f32; 6]> {
    rows.sort_unstable_by(|a, b| b[4].total_cmp(&a[4]));
    let area = |r: &[f32; 6]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let mut kept: Vec<[f32; 6]> = Vec::new();
    for row in rows {
        let overlaps = kept.iter().any(|k| {
            let w = (row[2].min(k[2]) - row[0].max(k[0])).max(0.0);
            let h = (row[3].min(k[3]) - row[1].max(k[1])).max(0.0);
            let inter = w * h;
            k[5] == row[5] && inter > threshold * (area(&row) + area(k) - inter)
        });
        if !overlaps {
            kept.push(row);
        }
    }
    kept
}

fn outline(
    image: &mut Rgb8Image,
    (x1, y1, x2, y2): (usize, usize, usize, usize),
    thickness: usize,
    colour: [u8; 3],
) {
    fill(image, (x1, y1), (x2, y1 + thickness), colour);
    fill(image, (x1, y2.saturating_sub(thickness)), (x2, y2), colour);
    fill(image, (x1, y1), (x1 + thickness, y2), colour);
    fill(image, (x2.saturating_sub(thickness), y1), (x2, y2), colour);
}

/// Paints `[x0, x1) × [y0, y1)`, clipped to the image.
fn fill(
    image: &mut Rgb8Image,
    (x0, y0): (usize, usize),
    (x1, y1): (usize, usize),
    colour: [u8; 3],
) {
    let (x1, y1) = (x1.min(image.width), y1.min(image.height));
    for y in y0..y1 {
        for x in x0..x1 {
            let offset = 3 * (y * image.width + x);
            image.pixels[offset..offset + 3].copy_from_slice(&colour);
        }
    }
}

/// `$EVENTCV_CACHE` (default `~/.cache/eventcv`) — the same root as the Python package's downloads.
fn cache_root() -> PathBuf {
    std::env::var_os("EVENTCV_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_default();
            home.join(".cache").join("eventcv")
        })
}

/// Where CoreML keeps compiled graphs, so a model compiles once rather than on every load.
fn coreml_cache() -> PathBuf {
    let dir = cache_root().join("coreml");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Points `ORT_DYLIB_PATH` at an ONNX Runtime beside the binary or in the active conda/pixi
/// environment, unless one is already chosen. The standalone binary has no Python package to do
/// this for it (`eventcv/_ort.py`), and the loader's default search finds neither place.
fn locate_runtime() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("ORT_DYLIB_PATH").is_some_and(|path| !path.is_empty()) {
            return;
        }
        let file = if cfg!(target_os = "windows") {
            "onnxruntime.dll"
        } else if cfg!(target_vendor = "apple") {
            "libonnxruntime.dylib"
        } else {
            "libonnxruntime.so"
        };
        let beside = std::env::current_exe()
            .ok()
            .and_then(|exe| Some(exe.parent()?.to_path_buf()));
        let candidates = [
            beside.clone(),
            beside.and_then(|dir| Some(dir.parent()?.join("lib"))),
            std::env::var_os("CONDA_PREFIX").map(|prefix| PathBuf::from(prefix).join("lib")),
        ];
        if let Some(found) = candidates
            .into_iter()
            .flatten()
            .map(|dir| dir.join(file))
            .find(|path| path.is_file())
        {
            // Before the first model loads, which is the only reader.
            std::env::set_var("ORT_DYLIB_PATH", found);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events(list: &[(i64, u16, u16, bool)]) -> VecDeque<Event> {
        list.iter()
            .map(|&(t_us, x, y, on)| Event { t_us, x, y, on })
            .collect()
    }

    #[test]
    fn histogram_counts_the_window_into_bins_and_clips() {
        let encoding = Encoding::Histogram {
            window_us: 5,
            downscale: 2,
            clip: 2.0,
        };
        let stream = events(&[
            (0, 0, 0, true),
            (5, 0, 0, true),
            (6, 1, 1, true),
            (7, 1, 1, true),
            (8, 3, 0, false),
        ]);
        // 4×2 sensor → 2×1 bins per polarity; the event at t=0 is outside (8 - 5, 8]. Three ON in
        // bin 0 clip to 2 → 1.0, one OFF in bin 1 → 0.5.
        let values = encode(&encoding, &stream, (4, 2));
        assert_eq!(values, vec![1.0, 0.0, 0.0, 0.5]);
    }

    #[test]
    fn tencode_keeps_the_latest_event_per_pixel() {
        let encoding = Encoding::Tencode { window_us: 100 };
        let stream = events(&[(0, 0, 0, true), (10, 0, 0, false), (20, 1, 0, true)]);
        let values = encode(&encoding, &stream, (2, 1));
        // pixel 0: latest is OFF at t=10 → G = 1 - 10/20; pixel 1: ON at the newest time → G = 0.
        assert_eq!(values, vec![0.0, 1.0, 0.5, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn mcts_windows_reach_back_by_count() {
        let encoding = Encoding::Mcts { counts: vec![1, 3] };
        let stream = events(&[
            (0, 0, 0, true),
            (10, 1, 0, false),
            (20, 0, 0, true),
            (40, 1, 0, true),
        ]);
        let values = encode(&encoding, &stream, (2, 1));
        // Window 0 (last event): its oldest is the newest, so it is empty.
        // Window 1 (last 3, oldest t=10): OFF at pixel 1 is t=10 — not strictly after, so 0;
        // ON at pixel 0 is t=20 → 10/30, at pixel 1 t=40 → 1.
        assert_eq!(values, vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 1.0]);
    }

    #[test]
    fn vtei_bins_time_and_gates_sparse_cells() {
        let encoding = Encoding::Vtei {
            window_us: 100,
            bins: 2,
            grid: (2, 1),
            min_count: 2,
        };
        // 4×1 sensor onto a 2×1 grid. Bin 0 (t 0..=4): cell 0 gets two events, last OFF; cell 1 one.
        // Bin 1: cell 1 gets two ON events.
        let stream = events(&[
            (0, 0, 0, true),
            (2, 1, 0, false),
            (3, 2, 0, true),
            (6, 3, 0, true),
            (10, 2, 0, true),
        ]);
        let values = encode(&encoding, &stream, (4, 1));
        assert_eq!(values, vec![-1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn voxel_splits_each_event_between_neighbouring_bins_newest_first() {
        let encoding = Encoding::Voxel {
            window_us: 100,
            bins: 3,
            grid: (2, 1),
        };
        // Times 0, 5, 10 → positions 0, 1, 2 across three bins; the middle event is OFF.
        let stream = events(&[(0, 0, 0, true), (5, 0, 0, false), (10, 1, 0, true)]);
        let values = encode(&encoding, &stream, (2, 1));
        // channel 0 = newest bin (2), channel 2 = oldest bin (0); cells (x=0, x=1).
        assert_eq!(values, vec![0.0, 1.0, -1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn segments_drop_weak_static_huge_and_duplicate_masks() {
        let mask = |cells: &[usize]| {
            let mut m = vec![-1.0_f32; 10];
            for &c in cells {
                m[c] = 1.0;
            }
            m
        };
        let rows = [
            mask(&[0, 1]),             // kept: strongest
            mask(&[0, 1, 2]),          // dropped: overlaps the first by 2/3
            mask(&[5]),                // dropped: quality too low
            mask(&[6]),                // dropped: prompt on a static cell
            mask(&[0, 1, 2, 3, 4, 5]), // dropped: over 40% of the frame
            mask(&[8, 9]),             // kept
        ];
        let masks = ArrayD::from_shape_vec(IxDyn(&[6, 2, 5]), rows.concat()).unwrap();
        let quality =
            ArrayD::from_shape_vec(IxDyn(&[6]), vec![0.95, 0.9, 0.5, 0.9, 0.9, 0.8]).unwrap();
        let activity =
            ArrayD::from_shape_vec(IxDyn(&[6]), vec![5.0, 5.0, 5.0, 1.0, 5.0, 3.0]).unwrap();
        let Found::Segments { grid, masks } =
            segments(&[masks, quality, activity], 0.75, 2.0, 0.4, 0.6)
        else {
            panic!("a segmenter decodes to segments");
        };
        assert_eq!(grid, (5, 2));
        let kept: Vec<Vec<usize>> = masks
            .iter()
            .map(|m| {
                m.iter()
                    .enumerate()
                    .filter(|(_, &v)| v)
                    .map(|(i, _)| i)
                    .collect()
            })
            .collect();
        assert_eq!(kept, vec![vec![0, 1], vec![8, 9]]);
    }

    #[test]
    fn suppression_keeps_the_strongest_of_an_overlapping_pair() {
        let rows = vec![
            [0.0, 0.0, 10.0, 10.0, 0.6, 0.0],
            [1.0, 1.0, 10.0, 10.0, 0.9, 0.0],
            [20.0, 20.0, 30.0, 30.0, 0.5, 0.0],
            [1.0, 1.0, 10.0, 10.0, 0.7, 1.0],
        ];
        let kept = suppress(rows, 0.5);
        let scores: Vec<f32> = kept.iter().map(|row| row[4]).collect();
        assert_eq!(scores, vec![0.9, 0.7, 0.5]);
    }

    #[test]
    fn history_keeps_what_the_encoder_reads() {
        let mut history = History::default();
        let mut builder = eventcv_core::EventStreamBuilder::new(1, 1, 0.001);
        for t in [0, 50, 100] {
            builder.push(0, 0, t, true);
        }
        let stream = builder.build();
        history.extend(&stream, (0, 60));
        assert_eq!(history.events.len(), 2);
        history.extend(&stream, (5, 0));
        assert_eq!(history.events.len(), 5);
    }

    #[test]
    fn boxes_are_outlined_in_their_class_colour() {
        let mut image = Rgb8Image {
            width: 16,
            height: 16,
            pixels: vec![0; 16 * 16 * 3],
        };
        Found::Boxes(vec![([2.0, 2.0, 14.0, 14.0], 0.9, "car".into(), 1)])
            .decorate(&mut image, (16, 16));
        let at = |x: usize, y: usize| &image.pixels[3 * (y * 16 + x)..][..3];
        assert_eq!(at(2, 2), PALETTE[1]);
        assert_eq!(at(13, 8), PALETTE[1]);
        assert_eq!(at(8, 8), [0, 0, 0]);
    }
}
