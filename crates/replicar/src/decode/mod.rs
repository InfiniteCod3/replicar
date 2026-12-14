//! Decode: the replay's network feed as typed values per frame with last-change frame.

mod attributes;
mod network;
mod tracker;

use std::collections::HashSet;

use boxcars::{HeaderProp, Replay};
use replicar_format::FrameIndex;

pub use network::*;
pub use tracker::DEMOLITION_REPEAT_WINDOW;

use crate::Error;

/// Decode a parsed replay's network frames.
pub fn decode(replay: &Replay) -> Result<NetworkReplay, Error> {
    let frames = &replay
        .network_frames
        .as_ref()
        .ok_or(Error::NoNetworkFrames)?
        .frames;
    if u32::try_from(frames.len()).is_err() {
        return Err(Error::TooManyFrames(frames.len()));
    }
    let name_of = |obj: boxcars::ObjectId| {
        usize::try_from(obj.0)
            .ok()
            .and_then(|i| replay.objects.get(i))
            .map(String::as_str)
    };
    let kfs: HashSet<usize> = replay
        .keyframes
        .iter()
        .map(|kf| kf.frame as usize)
        .collect();
    let (mut tr, mut decoded, mut prev_t) = (
        tracker::Tracker::default(),
        Vec::with_capacity(frames.len()),
        None::<f32>,
    );
    for (i, fr) in frames.iter().enumerate() {
        let (kf, idx) = (kfs.contains(&i), FrameIndex(i as u32));
        if prev_t.is_some_and(|p| fr.time < p) {
            tr.diagnostics.non_monotonic_frame_times += 1;
        }
        prev_t = Some(fr.time);
        for a in &fr.deleted_actors {
            tr.delete(ActorId(a.0));
        }
        for a in &fr.new_actors {
            if let Some(cls) = name_of(a.object_id) {
                tr.announce(ActorId(a.actor_id.0), cls, idx, &a.initial_trajectory);
            }
        }
        // Links first, so that every value below finds its car, component and player.
        for u in &fr.updated_actors {
            if let Some(p) = name_of(u.object_id) {
                tr.link(ActorId(u.actor_id.0), p, &u.attribute, idx);
            }
        }
        let mut rep = tracker::FrameReports::default();
        for u in &fr.updated_actors {
            if let Some(p) = name_of(u.object_id) {
                tr.observe(
                    ActorId(u.actor_id.0),
                    p,
                    &u.attribute,
                    &replay.names,
                    (idx, kf),
                    &mut rep,
                );
            }
        }
        decoded.push(tr.snapshot(idx, fr.time, fr.delta, rep));
    }
    let mut diag = tr.diagnostics;
    diag.map_name = replay
        .properties
        .iter()
        .find_map(|(n, p)| match (n.as_str(), p) {
            (attributes::HEADER_MAP_NAME, HeaderProp::Name(m) | HeaderProp::Str(m)) => {
                Some(m.clone())
            }
            _ => None,
        });
    diag.nonstandard_notes =
        tracker::nonstandard_notes(diag.map_name.as_deref(), &diag.game_settings);
    let int = |key: &str| {
        replay.properties.iter().find_map(|(n, p)| match p {
            HeaderProp::Int(v) if n == key => Some(*v),
            _ => None,
        })
    };
    Ok(NetworkReplay {
        header: ReplayHeader {
            game_type: replay.game_type.clone(),
            levels: replay.levels.clone(),
            final_scores: [
                int(attributes::HEADER_BLUE_SCORE),
                int(attributes::HEADER_ORANGE_SCORE),
            ],
            counted_stats: attributes::STAT_PROPERTIES
                .iter()
                .filter(|(_, p)| replay.objects.iter().any(|o| o == p))
                .map(|(k, _)| *k)
                .collect(),
        },
        frames: decoded,
        diagnostics: diag,
    })
}
