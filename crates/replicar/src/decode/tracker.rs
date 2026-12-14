//! The actor tracker: applies deletions, creations, links, and updates per frame.

use std::collections::{BTreeMap, HashMap};

use boxcars::{Attribute, RigidBody, Trajectory, Vector3f};
use replicar_format::{FrameIndex, Team};

use super::attributes::*;
use super::network::*;

/// Seconds within which a second demolition report of one victim is a repeat.
pub const DEMOLITION_REPEAT_WINDOW: f32 = 5.0;

macro_rules! mk {
    (Self => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { Self { $($f: $v,)* $(..$r)? } };
    ($($T:ident)::+ => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { $($T)::+ { $($f: $v,)* $(..$r)? } };
}
macro_rules! defs { ($($t:tt)*) => { $($t)* }; }

#[derive(Clone)]
enum ActorKind {
    Car,
    Ball,
    Player,
    Team(Team),
    Component(Component),
    GameEvent,
    Pad(String),
    Other,
}

#[derive(Clone, Copy)]
enum Component {
    Boost,
    Jump,
    DoubleJump,
    Dodge,
    FlipCar,
}

defs! {
    struct Actor { class: String, kind: ActorKind }
    /// What a frame's updates report besides values: events and pad records.
    #[derive(Default)]
    pub(super) struct FrameReports {
        pub(super) events: Vec<NetworkEvent>, pub(super) pad_records: Vec<PadRecord>,
    }
    #[derive(Default)]
    struct TrackedCar {
        created: FrameIndex, spawn: Option<SpawnPose>, body: NetworkBody,
        player_actor: Option<ActorId>, player_link_active: bool,
        boost: Option<NetworkValue<f32>>, boost_raw: Option<NetworkValue<u8>>,
        inputs: NetworkInputs,
    }
    #[derive(Default)]
    struct TrackedPlayer {
        unique_id: Option<String>, player_id: Option<i32>, name: Option<String>,
        team_actor: Option<ActorId>, body_product_ids: [Option<NetworkValue<u32>>; 2],
        stats: PlayerStats, ping_raw: Option<NetworkValue<u8>>,
    }
    #[derive(Default)]
    pub(super) struct Tracker {
        actors: HashMap<ActorId, Actor>, cars: HashMap<ActorId, TrackedCar>,
        players: HashMap<ActorId, TrackedPlayer>, components: HashMap<ActorId, ActorId>,
        ball: Option<(ActorId, NetworkBody)>, team_scores: [Option<NetworkValue<i32>>; 2],
        seconds_remaining: Option<NetworkValue<i32>>, overtime: Option<NetworkValue<bool>>,
        game_state: Option<NetworkValue<GameState>>, scored_on_this_pause: Vec<Team>,
        pad_reported: HashMap<ActorId, u8>, demolished_at: HashMap<ActorId, f32>,
        dodges_refreshed: HashMap<ActorId, i32>, player_owner: HashMap<ActorId, CarLife>,
        last_player_keys: HashMap<ActorId, PlayerKey>, pub(super) diagnostics: DecodeDiagnostics,
    }
}

defs! {
    fn classify(c: &str) -> ActorKind {
        if c.contains("Archetypes.Car.Car") || c.ends_with(".Car_Default") {
            return ActorKind::Car;
        }
        if c.contains("Archetypes.Ball.Ball") || c.ends_with(".Ball_Default") {
            return ActorKind::Ball;
        }
        if c.ends_with("Team0") { return ActorKind::Team(Team::Blue); }
        if c.ends_with("Team1") { return ActorKind::Team(Team::Orange); }
        if c.contains("__PRI_TA") { return ActorKind::Player; }
        if c.contains("GameEvent_Soccar") { return ActorKind::GameEvent; }
        if let Some(at) = c.find("VehiclePickup_Boost") {
            return ActorKind::Pad(c[at..].to_owned());
        }
        let comps = [
            ("CarComponent_Boost", Component::Boost),
            ("CarComponent_DoubleJump", Component::DoubleJump),
            ("CarComponent_Jump", Component::Jump),
            ("CarComponent_Dodge", Component::Dodge),
            ("CarComponent_FlipCar", Component::FlipCar),
        ];
        comps.into_iter().find(|(p, _)| c.contains(p))
            .map_or(ActorKind::Other, |(_, k)| ActorKind::Component(k))
    }
    fn vec3(v: Vector3f) -> [f32; 3] { [v.x, v.y, v.z] }
    fn axis(b: u8) -> f32 {
        if b >= 128 { f32::from(b - 128) / 127.0 } else { (f32::from(b) - 128.0) / 128.0 }
    }
    fn linked_actor(attr: &Attribute) -> Option<ActorId> {
        match attr { Attribute::ActiveActor(l) if l.active => Some(ActorId(l.actor.0)), _ => None }
    }
    fn actor_id(id: boxcars::ActorId) -> ActorId { ActorId(id.0) }
    fn nv<T>(v: T, f: FrameIndex) -> NetworkValue<T> { NetworkValue::replay(v, f) }
    fn set_kf<T: PartialEq>(slot: &mut Option<NetworkValue<T>>, v: T, f: FrameIndex, kf: bool) {
        if !(kf && slot.as_ref().is_some_and(|s| s.value == v)) { *slot = Some(nv(v, f)); }
    }
    fn set_boost(c: &mut TrackedCar, raw: u8, f: FrameIndex, kf: bool) {
        if !(kf && c.boost_raw.as_ref().is_some_and(|v| v.value == raw)) {
            (c.boost_raw, c.boost) =
                (Some(nv(raw, f)), Some(nv(f32::from(raw) * (100.0 / 255.0), f)));
        }
    }
    fn same_v<T: PartialEq>(s: &Option<NetworkValue<T>>, v: &T) -> bool {
        s.as_ref().is_some_and(|x| &x.value == v)
    }
impl NetworkBody {
    fn is_moving_duplicate(&self, b: &RigidBody) -> bool {
        let Some(vel) = b.linear_velocity else { return false };
        let v = vec3(vel);
        let sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if !sq.is_finite() || sq <= 100.0 { return false; }
        let r = b.rotation;
        same_v(&self.position, &vec3(b.location)) && same_v(&self.rotation, &[r.x, r.y, r.z, r.w])
            && same_v(&self.sleeping, &b.sleeping) && same_v(&self.linear_velocity, &v)
            && self.angular_velocity_raw.as_ref().map(|w| w.value) == b.angular_velocity.map(vec3)
    }
    fn update(&mut self, b: &RigidBody, f: FrameIndex) {
        let r = b.rotation;
        (self.position, self.rotation, self.sleeping) = (
            Some(nv(vec3(b.location), f)), Some(nv([r.x, r.y, r.z, r.w], f)),
            Some(nv(b.sleeping, f)),
        );
        if let Some(v) = b.linear_velocity { self.linear_velocity = Some(nv(vec3(v), f)); }
        if let Some(a) = b.angular_velocity { self.angular_velocity_raw = Some(nv(vec3(a), f)); }
    }
}
impl SpawnPose {
    fn from_trajectory(traj: &Trajectory, frame: FrameIndex) -> Option<Self> {
        let loc = traj.location?;
        let rotation = traj.rotation.as_ref().and_then(|r| {
            let lvl = |v: Option<i8>| v.is_none_or(|v| v.abs() <= 1);
            (lvl(r.yaw) && lvl(r.roll)).then(|| {
                let a = f32::from(r.pitch.unwrap_or(0)) * std::f32::consts::PI / 128.0;
                [0.0, 0.0, (a / 2.0).sin(), (a / 2.0).cos()]
            })
        });
        Some(mk!(Self => position = [loc.x as f32, loc.y as f32, loc.z as f32];
            rotation = rotation; frame = frame))
    }
}
impl Tracker {
    pub(super) fn delete(&mut self, id: ActorId) {
        let Some(actor) = self.actors.remove(&id) else { return };
        match actor.kind {
            ActorKind::Car => {
                self.cars.remove(&id); self.components.retain(|_, c| *c != id);
                self.dodges_refreshed.remove(&id); self.demolished_at.remove(&id);
            }
            ActorKind::Ball => if self.ball.as_ref().is_some_and(|(b, _)| *b == id) {
                self.ball = None;
            },
            ActorKind::Player => {
                self.players.remove(&id);
                for c in self.cars.values_mut().filter(|c| c.player_actor == Some(id)) {
                    (c.player_actor, c.player_link_active) = (None, false);
                    self.diagnostics.players_deleted_with_cars += 1;
                }
                self.player_owner.remove(&id);
            }
            ActorKind::Component(_) => { self.components.remove(&id); }
            ActorKind::Pad(_) => { self.pad_reported.remove(&id); }
            ActorKind::Team(_) | ActorKind::GameEvent | ActorKind::Other => {}
        }
    }
    pub(super) fn announce(
        &mut self, id: ActorId, class: &str, frame: FrameIndex, traj: &Trajectory,
    ) {
        if let Some(ex) = self.actors.get(&id) {
            if ex.class == class { self.diagnostics.repeated_actor_announcements += 1; return; }
            self.diagnostics.actor_class_replacements += 1; self.delete(id);
        }
        let kind = classify(class);
        match kind {
            ActorKind::Car => {
                let c = mk!(TrackedCar => created = frame;
                    spawn = SpawnPose::from_trajectory(traj, frame); ..Default::default());
                self.cars.insert(id, c);
            }
            ActorKind::Ball => self.ball = Some((id, NetworkBody::default())),
            ActorKind::Player => { self.players.insert(id, TrackedPlayer::default()); }
            _ => {}
        }
        self.actors.insert(id, mk!(Actor => class = class.to_owned(); kind = kind));
    }
    pub(super) fn link(
        &mut self, actor: ActorId, property: &str, attr: &Attribute, frame: FrameIndex,
    ) {
        macro_rules! pl_set { ($p:ident $f:ident $e:expr) => {
            if let (Some(p), Attribute::$p(v)) = (self.players.get_mut(&actor), attr) {
                p.$f = $e(v);
            }
        }; }
        match property {
            PAWN_PLAYER => {
                if let (Some(c), Attribute::ActiveActor(l)) = (self.cars.get_mut(&actor), attr) {
                    c.player_link_active = l.active;
                    if l.active {
                        let (pl, life) = (
                            actor_id(l.actor),
                            mk!(CarLife => actor = actor; created = c.created),
                        );
                        c.player_actor = Some(pl);
                        if let Some(prev) = self.player_owner.insert(pl, life) && prev != life {
                            self.diagnostics.replacement_cars_linked += 1;
                            if c.created != frame {
                                self.diagnostics.replacement_cars_linked_after_creation += 1;
                            }
                        }
                    }
                }
            }
            PLAYER_TEAM => if let Some(p) = self.players.get_mut(&actor) {
                p.team_actor = linked_actor(attr);
            },
            COMPONENT_VEHICLE => match linked_actor(attr) {
                Some(car) => { self.components.insert(actor, car); }
                None => { self.components.remove(&actor); }
            },
            PLAYER_UNIQUE_ID => pl_set!(UniqueId unique_id |id| serde_json::to_string(id).ok()),
            PLAYER_ID => pl_set!(Int player_id |id: &i32| Some(*id)),
            PLAYER_NAME => pl_set!(String name |nm: &String| Some(nm.clone())),
            _ => {}
        }
    }
    fn obs_rb(&mut self, a: ActorId, b: &RigidBody, fr: FrameIndex, kf: bool) {
        let body = match self.actors.get(&a).map(|x| &x.kind) {
            Some(ActorKind::Car) => self.cars.get_mut(&a).map(|c| &mut c.body),
            Some(ActorKind::Ball) => self.ball.as_mut().filter(|(bl, _)| *bl == a).map(|(_, s)| s),
            _ => { self.diagnostics.unknown_actor_updates += 1; return; }
        };
        if let Some(st) = body && !(kf && st.is_moving_duplicate(b)) { st.update(b, fr); }
    }
    fn obs_comp(&mut self, a: ActorId, raw: u8, fr: FrameIndex, kf: bool) {
        let Some(&ActorKind::Component(comp)) = self.actors.get(&a).map(|x| &x.kind) else { return };
        let Some(c) = self.comp_car(a) else { return };
        let slot = match comp {
            Component::Boost => &mut c.inputs.boost_active_raw,
            Component::Jump => &mut c.inputs.jump_active_raw,
            Component::DoubleJump => &mut c.inputs.double_jump_active_raw,
            Component::Dodge => &mut c.inputs.dodge_active_raw,
            Component::FlipCar => &mut c.inputs.flip_car_active_raw,
        };
        set_kf(slot, raw, fr, kf);
    }
    fn obs_pad(&mut self, a: ActorId, p: &boxcars::PickupNew, rep: &mut FrameReports) {
        let pad_name = match self.actors.get(&a).map(|x| &x.kind) {
            Some(ActorKind::Pad(n)) => Some(n.clone()),
            _ => None,
        };
        let counts = p.instigator.is_some() && p.picked_up != 255;
        let repeat = counts && self.pad_reported.get(&a) == Some(&p.picked_up);
        if counts { self.pad_reported.insert(a, p.picked_up); }
        rep.pad_records.push(mk!(PadRecord => pad = a; pad_name = pad_name;
            instigator_car = p.instigator.map(actor_id);
            picked_up_raw = p.picked_up; repeat = repeat));
    }
    pub(super) fn observe(
        &mut self, actor: ActorId, property: &str, attr: &Attribute,
        state_names: &[String], (fr, kf): (FrameIndex, bool), rep: &mut FrameReports,
    ) {
        macro_rules! on {
            (car $p:ident $f:ident $e:expr) => {
                if let (Some(c), Attribute::$p(x)) = (self.cars.get_mut(&actor), attr) {
                    set_kf(&mut c.inputs.$f, $e(x), fr, kf);
                }
            };
            (comp $p:ident $f:ident $e:expr) => {
                if let (Some(c), Attribute::$p(x)) = (self.comp_car(actor), attr) {
                    set_kf(&mut c.inputs.$f, $e(x), fr, kf);
                }
            };
            (bst $p:ident $e:expr) => {
                if let (Some(c), Attribute::$p(x)) = (self.comp_car(actor), attr) {
                    set_boost(c, $e(x), fr, kf);
                }
            };
            (demo $r:expr; $ac:expr; $vc:expr; $ap:expr; $sd:expr; $av:expr; $vv:expr) => {
                rep.events.push(mk!(NetworkEvent::Demolition =>
                    report = $r; attacker_car = $ac; victim_car = $vc; attacker_player = $ap;
                    self_demolition = $sd; attacker_velocity_raw = vec3($av);
                    victim_velocity_raw = vec3($vv); repeat = false
                ))
            };
            (fx $p:ident $r:ident) => {
                if let Attribute::$p(d) = attr {
                    let (a, v) = (d.attacker_flag.then_some(actor_id(d.attacker)),
                        d.victim_flag.then_some(actor_id(d.victim)));
                    on!(demo DemolitionReport::$r; a; v; None; false;
                        d.attack_velocity; d.victim_velocity);
                }
            };
            (pl $p:ident $body:expr) => {
                if let (Some(p), Attribute::$p(x)) = (self.players.get_mut(&actor), attr) {
                    $body(p, x);
                }
            };
            (opt $slot:ident $p:ident) => {
                if let Attribute::$p(v) = attr { self.$slot = Some(nv(*v, fr)); }
            };
        }
        match property {
            RIGID_BODY => if let Attribute::RigidBody(b) = attr { self.obs_rb(actor, b, fr, kf); },
            THROTTLE => on!(car Byte throttle |x: &u8| axis(*x)),
            STEER => on!(car Byte steer |x: &u8| axis(*x)),
            HANDBRAKE => on!(car Boolean handbrake |x: &bool| *x),
            BOOST_AMOUNT => on!(bst Byte |x: &u8| *x),
            BOOST => on!(bst ReplicatedBoost |b: &boxcars::ReplicatedBoost| b.boost_amount),
            DODGE_TORQUE => on!(comp Location dodge_torque_raw |t: &Vector3f| vec3(*t)),
            COMPONENT_ACTIVE => if let Attribute::Byte(raw) = attr {
                self.obs_comp(actor, *raw, fr, kf);
            },
            TEAM_SCORE => if let (Some(Actor { kind: ActorKind::Team(t), .. }), Attribute::Int(s)) =
                (self.actors.get(&actor), attr)
            { self.team_scores[usize::from(t.number())] = Some(nv(*s, fr)); },
            SECONDS_REMAINING => on!(opt seconds_remaining Int),
            OVERTIME => on!(opt overtime Boolean),
            GAME_STATE => if let Attribute::Int(i) = attr
                && let Some(nm) = usize::try_from(*i).ok().and_then(|u| state_names.get(u))
            {
                let st = GameState::from_name(nm);
                if !matches!(st, GameState::PostGoalScored | GameState::ReplayPlayback) {
                    self.scored_on_this_pause.clear();
                }
                self.game_state = Some(nv(st, fr));
            },
            SCORED_ON_TEAM => if let Attribute::Byte(n) = attr
                && let Some(team) = Team::from_number(*n)
                && !self.scored_on_this_pause.contains(&team)
            {
                self.scored_on_this_pause.push(team);
                rep.events.push(NetworkEvent::GoalScoredOn { team });
            },
            MUTATOR_INDEX | BALL_GRAVITY_SCALE | BALL_MAX_SPEED_SCALE | MAX_NUM_JUMPS => {
                let v = match attr {
                    Attribute::Int(v) => Some(v.to_string()),
                    Attribute::Float(v) => Some(v.to_string()),
                    _ => None,
                };
                if let Some(v) = v {
                    let seen = self.diagnostics.game_settings
                        .entry(property.to_owned()).or_default();
                    if !seen.contains(&v) { seen.push(v); }
                }
            }
            DODGES_REFRESHED => if let Attribute::Int(cnt) = attr
                && self.dodges_refreshed.insert(actor, *cnt).is_some_and(|b| *cnt > b)
            { rep.events.push(NetworkEvent::FlipReset { car: actor, count: *cnt }); },
            DEMOLISH_EXTENDED => if let Attribute::DemolishExtended(d) = attr {
                let act = |a: &boxcars::ActiveActor| a.active.then_some(actor_id(a.actor));
                on!(demo DemolitionReport::Extended; act(&d.attacker); act(&d.victim);
                    act(&d.attacker_pri); d.self_demolish; d.attacker_velocity; d.victim_velocity);
            },
            DEMOLISH => on!(fx Demolish Plain),
            DEMOLISH_GOAL_EXPLOSION => on!(fx DemolishFx GoalExplosion),
            PAD_PICKUP => if let Attribute::PickupNew(p) = attr { self.obs_pad(actor, p, rep); },
            PLAYER_PING =>
                on!(pl Byte |p: &mut TrackedPlayer, x: &u8| p.ping_raw = Some(nv(*x, fr))),
            PLAYER_LOADOUTS =>
                on!(pl TeamLoadout |p: &mut TrackedPlayer, l: &boxcars::TeamLoadout| {
                    p.body_product_ids = [Some(nv(l.blue.body, fr)), Some(nv(l.orange.body, fr))];
                }),
            _ => {
                macro_rules! stats { ($($p:ident => $f:ident)*) => {
                    match property {
                        $($p => self.player_stat(actor, attr, fr, |s| &mut s.$f),)* _ => {}
                    }
                }; }
                stats! {
                    PLAYER_MATCH_SCORE => match_score PLAYER_GOALS => goals
                    PLAYER_ASSISTS => assists PLAYER_SAVES => saves PLAYER_SHOTS => shots
                    PLAYER_DEMOLITIONS => demolitions PLAYER_EPIC_SAVES => epic_saves
                    PLAYER_CLEARS => clears PLAYER_CENTERS => centers
                    PLAYER_AERIAL_HITS => aerial_hits PLAYER_FIRST_TOUCHES => first_touches
                    PLAYER_CROSSBAR_HITS => crossbar_hits PLAYER_BICYCLE_HITS => bicycle_hits
                    PLAYER_JUGGLE_HITS => juggle_hits PLAYER_FLIP_RESETS => flip_resets
                    PLAYER_TIMES_DEMOLISHED => times_demolished
                }
            }
        }
    }
    fn comp_car(&mut self, comp: ActorId) -> Option<&mut TrackedCar> {
        let car = *self.components.get(&comp)?; self.cars.get_mut(&car)
    }
    fn player_stat(
        &mut self, actor: ActorId, attr: &Attribute, f: FrameIndex,
        field: impl FnOnce(&mut PlayerStats) -> &mut Option<NetworkValue<i32>>,
    ) {
        if let (Some(p), Attribute::Int(v)) = (self.players.get_mut(&actor), attr) {
            *field(&mut p.stats) = Some(nv(*v, f));
        }
    }
    pub(super) fn snapshot(
        &mut self, index: FrameIndex, time: f32, delta: f32, reports: FrameReports,
    ) -> NetworkFrame {
        let FrameReports { mut events, pad_records } = reports;
        for ev in &mut events {
            if let NetworkEvent::Demolition { report, victim_car: Some(v), repeat, .. } = ev
                && *report != DemolitionReport::GoalExplosion
            {
                *repeat = self.demolished_at.get(v)
                    .is_some_and(|&at| time - at < DEMOLITION_REPEAT_WINDOW);
                if !*repeat { self.demolished_at.insert(*v, time); }
            }
        }
        if self.seconds_remaining.as_ref().is_some_and(|c| c.value == 300) {
            for s in self.team_scores.iter_mut().filter(|s| s.is_none()) {
                *s = Some(mk!(NetworkValue =>
                    value = 0; frame = index; source = ValueSource::InferredMatchStart));
            }
        }
        let mut players: Vec<NetworkPlayer> = self.players.iter().map(|(&actor, tp)| {
            let key = tp.unique_id.clone()
                .or_else(|| tp.player_id.map(|id| format!("player_id:{id}")))
                .unwrap_or_else(|| format!("actor:{}", actor.0));
            let team = tp.team_actor.and_then(|t| self.actors.get(&t)).and_then(|a| match a.kind {
                ActorKind::Team(t) => Some(t),
                _ => None,
            });
            mk!(NetworkPlayer => actor = actor; key = PlayerKey(key); name = tp.name.clone();
                team = team; body_product_ids = tp.body_product_ids.clone();
                stats = tp.stats.clone(); ping_raw = tp.ping_raw.clone())
        }).collect();
        players.sort_by_key(|p| p.actor);
        for p in &players {
            if self.last_player_keys.insert(p.actor, p.key.clone()).is_some_and(|pr| pr != p.key) {
                self.diagnostics.player_key_changes += 1;
            }
        }
        let by_a: HashMap<ActorId, &NetworkPlayer> = players.iter().map(|p| (p.actor, p)).collect();
        let mut cars: Vec<NetworkCar> = self.cars.iter().map(|(&actor, tc)| {
            let pl = tc.player_actor.and_then(|id| by_a.get(&id));
            let team = pl.and_then(|p| p.team);
            let bpi = pl.zip(team)
                .and_then(|(p, t)| p.body_product_ids[usize::from(t.number())].clone());
            mk!(NetworkCar => life = mk!(CarLife => actor = actor; created = tc.created);
                player = pl.map(|p| p.key.clone()); player_link_active = tc.player_link_active;
                team = team; body_product_id = bpi; body = tc.body.clone();
                boost = tc.boost.clone(); boost_raw = tc.boost_raw.clone();
                inputs = tc.inputs.clone();
                spawn_pose = tc.spawn.clone().filter(|_| tc.body.position.is_none()))
        }).collect();
        cars.sort_by_key(|c| c.life.actor);
        self.diagnostics.unlinked_car_frames += cars.iter().filter(|c| c.player.is_none()).count();
        mk!(NetworkFrame => index = index; time = time; delta = delta;
            ball = self.ball.as_ref().map(|(_, b)| b.clone()); cars = cars; players = players;
            team_scores = self.team_scores.clone();
            seconds_remaining = self.seconds_remaining.clone();
            overtime = self.overtime.clone(); game_state = self.game_state.clone();
            events = events; pad_records = pad_records)
    }
}
}

const KNOWN_MAPS: &str = concat!(
    "chn_stadium_p,eurostadium_dusk_p,eurostadium_night_p,eurostadium_p,ff_dusk_p,",
    "farm_grs_p,neotokyo_standard_p,park_rainy_p,stadium_10a_p,stadium_p,",
    "trainstation_dawn_p,trainstation_night_p,underwater_grs_p,utopiastadium_dusk_p,",
    "beach_night_p,cs_day_p,cs_p,woods_p",
);

pub(super) fn nonstandard_notes(
    map: Option<&str>,
    settings: &BTreeMap<String, Vec<String>>,
) -> Vec<String> {
    let mut notes = Vec::new();
    match map {
        None => notes.push("the replay header has no MapName".to_owned()),
        Some(m) if !KNOWN_MAPS.split(',').any(|k| k == m.to_lowercase()) => {
            notes.push(format!("map {m} is not one of the maps measured on train"))
        }
        Some(_) => {}
    }
    for (name, values) in settings {
        if name == MAX_NUM_JUMPS {
            for v in values {
                notes.push(format!(
                    "{name} = {v} (not sent in standard matches: a jump mutator)"
                ));
            }
            continue;
        }
        let std_s = if name == MUTATOR_INDEX { "-1" } else { "1" };
        let std_v: f32 = std_s.parse().unwrap_or(0.0);
        for v in values {
            if !(v == std_s || v.parse::<f32>().is_ok_and(|x| (x - std_v).abs() < 1e-6)) {
                notes.push(format!("{name} = {v} (standard {std_s})"));
            }
        }
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    defs! {
            fn nt() -> Trajectory { mk!(Trajectory => location = None; rotation = None) }
            fn v3(x: f32, y: f32, z: f32) -> Vector3f { mk!(Vector3f => x = x; y = y; z = z) }
            fn rb(x: f32, vx: f32) -> Attribute {
                let q = mk!(boxcars::Quaternion => x = 0.0; y = 0.0; z = 0.0; w = 1.0);
                Attribute::RigidBody(mk!(RigidBody =>
                    sleeping = false; location = v3(x, 100.0, 200.0); rotation = q;
                    linear_velocity = Some(v3(vx, 0.0, 0.0));
                    angular_velocity = Some(v3(0.0, 1.0, 0.0))
                ))
            }
            #[derive(Default)]
            struct H(Tracker);
            impl H {
        fn obs(&mut self, a: i32, p: &str, attr: Attribute, fr: u32, kf: bool) -> FrameReports {
            let mut r = FrameReports::default();
            self.0.observe(ActorId(a), p, &attr, &[], (FrameIndex(fr), kf), &mut r);
            r
        }
        fn s(&mut self, a: i32, p: &str, attr: Attribute) -> FrameReports {
            self.obs(a, p, attr, 0, false)
        }
        fn ann(&mut self, a: i32, cls: &str, fr: u32) {
            self.0.announce(ActorId(a), cls, FrameIndex(fr), &nt());
        }
        fn link(&mut self, a: i32, p: &str, t: i32, fr: u32) {
            let aa = Attribute::ActiveActor(
                mk!(boxcars::ActiveActor => active = true; actor = boxcars::ActorId(t)),
            );
            self.0.link(ActorId(a), p, &aa, FrameIndex(fr));
        }
        fn cpos(&self) -> FrameIndex {
            self.0.cars[&ActorId(1)].body.position.as_ref().unwrap().frame
        }
        fn ping(&mut self, f: u32, a: i32) -> Option<(u8, FrameIndex)> {
            let nf = self.0.snapshot(FrameIndex(f), 0.0, 0.0, FrameReports::default());
            nf.players.iter().find(|p| p.actor == ActorId(a)).unwrap()
                .ping_raw.as_ref().map(|p| (p.value, p.frame))
        }
        fn batch(
            &mut self,
            (fr, kf, cx, bx, bst, ba, da, thr, stq):
                (u32, bool, f32, f32, u8, u8, u8, u8, Option<f32>),
        ) {
            self.obs(1, RIGID_BODY, rb(cx, 1000.0), fr, kf);
            self.obs(2, RIGID_BODY, rb(bx, 500.0), fr, kf);
            self.obs(10, BOOST_AMOUNT, Attribute::Byte(bst), fr, kf);
            self.obs(10, COMPONENT_ACTIVE, Attribute::Byte(ba), fr, kf);
            self.obs(11, COMPONENT_ACTIVE, Attribute::Byte(da), fr, kf);
            self.obs(1, THROTTLE, Attribute::Byte(thr), fr, kf);
            if let Some(y) = stq {
                self.obs(11, DODGE_TORQUE, Attribute::Location(v3(0.0, y, 0.0)), fr, kf);
            }
        }
    }
    #[test] fn flip_resets_are_increases_of_the_refresh_counter() {
        let mut h = H::default();
        for (a, n, exp) in
            [(5, 0, None), (5, 0, None), (5, 1, Some(1)), (5, 1, None), (6, 3, None)]
        {
            let want = exp.map_or_else(Vec::new, |count| vec![
                NetworkEvent::FlipReset { car: ActorId(a), count },
            ]);
            assert_eq!(h.s(a, DODGES_REFRESHED, Attribute::Int(n)).events, want);
        }
        h.ann(5, "Archetypes.Car.Car_Default", 0);
        h.0.delete(ActorId(5));
        assert!(h.s(5, DODGES_REFRESHED, Attribute::Int(1)).events.is_empty());
    }
    #[test] fn a_spawn_trajectory_gives_a_location_and_a_heading() {
        let tr = |yaw, pitch, roll| mk!(Trajectory =>
            location = Some(mk!(boxcars::Vector3i => x = 256; y = -3840; z = 36));
            rotation = Some(mk!(boxcars::Rotation => yaw = yaw; pitch = pitch; roll = roll))
        );
        let sp = SpawnPose::from_trajectory(&tr(Some(-1), Some(64), None), FrameIndex(7)).unwrap();
        let ([x, y, z, w], half) = (sp.rotation.unwrap(), std::f32::consts::FRAC_1_SQRT_2);
        assert!(sp.position == [256.0, -3840.0, 36.0] && x == 0.0 && y == 0.0
            && (z - half).abs() < 1e-5 && (w - half).abs() < 1e-5);
        assert!(SpawnPose::from_trajectory(&tr(Some(13), Some(90), Some(75)), FrameIndex(7))
            .unwrap().rotation.is_none());
        assert!(SpawnPose::from_trajectory(&nt(), FrameIndex(7)).is_none());
    }
    #[test] fn replacement_cars_and_deleted_players_are_counted() {
        let mut h = H::default();
        h.ann(5, "TAGame.Default__PRI_TA", 0);
        h.ann(1, "Archetypes.Car.Car_Default", 0);
        h.link(1, PAWN_PLAYER, 5, 0);
        assert_eq!(h.0.diagnostics.replacement_cars_linked, 0);
        h.ann(2, "Archetypes.Car.Car_Default", 10);
        h.link(2, PAWN_PLAYER, 5, 12);
        let d = &h.0.diagnostics;
        assert_eq!((d.replacement_cars_linked, d.replacement_cars_linked_after_creation), (1, 1));
        h.0.delete(ActorId(5));
        assert_eq!(h.0.diagnostics.players_deleted_with_cars, 2);
        assert!(h.0.cars.values().all(|c| c.player_actor.is_none() && !c.player_link_active));
    }
    #[test] fn nonstandard_settings_and_unknown_maps_are_reported() {
        let s = BTreeMap::from([(MUTATOR_INDEX.into(), vec!["-1".into()]),
            (BALL_GRAVITY_SCALE.into(), vec!["1".into(), "0.5".into()])]);
        let notes = nonstandard_notes(Some("Stadium_P"), &s);
        assert!(notes.len() == 1 && notes[0].contains("BallGravityScale = 0.5"));
        assert!(nonstandard_notes(Some("SomeNewMap_P"), &BTreeMap::new())[0]
            .contains("SomeNewMap_P"));
        assert!(nonstandard_notes(Some("CS_P"), &BTreeMap::new()).is_empty());
        for k in [MUTATOR_INDEX, MAX_NUM_JUMPS] {
            let map = BTreeMap::from([(k.into(), vec!["3".into()])]);
            assert_eq!(nonstandard_notes(Some("Stadium_P"), &map).len(), 1);
        }
    }
    #[test] fn a_demolition_reported_again_within_the_window_is_a_repeat() {
        let mut h = H::default();
        let snap = |h: &mut H, fr, time, vic| {
            let d = mk!(NetworkEvent::Demolition =>
                report = DemolitionReport::Extended; attacker_car = Some(ActorId(1));
                victim_car = Some(ActorId(vic)); attacker_player = None; self_demolition = false;
                attacker_velocity_raw = [0.0; 3]; victim_velocity_raw = [0.0; 3]; repeat = false
            );
            let reps = mk!(FrameReports => events = vec![d]; pad_records = Vec::new());
            let f = h.0.snapshot(FrameIndex(fr), time, 0.03, reps);
            matches!(&f.events[0], NetworkEvent::Demolition { repeat: true, .. })
        };
        assert!(!snap(&mut h, 0, 10.0, 7) && snap(&mut h, 1, 11.7, 7) && !snap(&mut h, 2, 11.8, 8) && !snap(&mut h, 3, 16.1, 7));
        h.ann(8, "Archetypes.Car.Car_Default", 3);
        h.0.delete(ActorId(8));
        assert!(!snap(&mut h, 4, 12.0, 8));
    }
    #[test] fn a_recycled_pad_does_not_inherit_the_pickup_counter() {
        let mut h = H::default();
        let a = || Attribute::PickupNew(
            mk!(boxcars::PickupNew => instigator = Some(boxcars::ActorId(3)); picked_up = 1),
        );
        assert!(!h.s(9, PAD_PICKUP, a()).pad_records[0].repeat
            && h.s(9, PAD_PICKUP, a()).pad_records[0].repeat);
        h.ann(9, "TAGame.VehiclePickup_Boost_TA_1", 0);
        h.0.delete(ActorId(9));
        assert!(!h.s(9, PAD_PICKUP, a()).pad_records[0].repeat);
    }
    #[test] fn the_raw_ping_is_kept_with_its_frame() {
        let mut h = H::default();
        for a in [6, 15] { h.0.players.insert(ActorId(a), TrackedPlayer::default()); }
        h.obs(6, PLAYER_PING, Attribute::Byte(9), 1, false);
        h.obs(99, PLAYER_PING, Attribute::Byte(77), 1, false);
        h.obs(15, PLAYER_PING, Attribute::Int(5), 1, false);
        assert_eq!((h.ping(1, 6), h.ping(1, 15)), (Some((9, FrameIndex(1))), None));
        h.obs(15, PLAYER_PING, Attribute::Byte(0), 5, false);
        assert_eq!(h.ping(6, 15), Some((0, FrameIndex(5))));
    }
    #[test] fn keyframe_exact_duplicates_do_not_restamp_frames() {
        let mut h = H::default();
        for (id, cls) in [(1, "Archetypes.Car.Car_Default"), (2, "Archetypes.Ball.Ball_Default"),
            (10, "TAGame.CarComponent_Boost_TA"), (11, "TAGame.CarComponent_Dodge_TA")] {
            h.ann(id, cls, 0);
        }
        for c in [10, 11] { h.link(c, COMPONENT_VEHICLE, 1, 0); }
        h.batch((0, true, 500.0, 0.0, 200, 5, 3, 255, Some(2.24)));
        assert_eq!(h.cpos(), FrameIndex(0));
        h.batch((10, false, 600.0, 50.0, 180, 7, 5, 200, None));
        h.batch((15, true, 600.0, 50.0, 180, 7, 5, 200, Some(2.24)));
        let c = &h.0.cars[&ActorId(1)];
        let bfr = h.0.ball.as_ref().unwrap().1.position.as_ref().unwrap().frame;
        let frms = [
            h.cpos(), bfr, c.boost.as_ref().unwrap().frame, c.boost_raw.as_ref().unwrap().frame,
            c.inputs.boost_active_raw.as_ref().unwrap().frame,
            c.inputs.dodge_active_raw.as_ref().unwrap().frame,
            c.inputs.throttle.as_ref().unwrap().frame,
        ];
        assert!(frms.into_iter().all(|f| f == FrameIndex(10))
            && c.inputs.dodge_torque_raw.as_ref().unwrap().frame == FrameIndex(0));
        h.obs(1, RIGID_BODY, rb(600.0, 1000.0), 16, false);
        assert_eq!(h.cpos(), FrameIndex(16));
        h.obs(1, RIGID_BODY, rb(700.0, 1000.0), 20, true);
        h.obs(10, BOOST_AMOUNT, Attribute::Byte(150), 20, true);
        assert_eq!(
            (h.cpos(), h.0.cars[&ActorId(1)].boost.as_ref().unwrap().frame),
            (FrameIndex(20), FrameIndex(20)),
        );
        h.obs(1, RIGID_BODY, rb(700.0, 0.0), 25, false);
        h.obs(1, RIGID_BODY, rb(700.0, 0.0), 30, true);
        assert_eq!(h.cpos(), FrameIndex(30));
    }
        }
}
