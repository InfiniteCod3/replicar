//! The network property names read by the decoder.

macro_rules! str_consts {
    ($($n:ident = $v:literal;)*) => { $(pub(super) const $n: &str = $v;)* };
}
macro_rules! stat_consts {
    ($(($k:ident $n:ident $v:literal)),* $(,)?) => {
        $(pub(super) const $n: &str = $v;)*
        /// Match statistics mapped to their network property names.
        pub(super) const STAT_PROPERTIES: [(replicar_format::StatKind, &str); 15] =
            [$((replicar_format::StatKind::$k, $n),)*];
    };
}

str_consts! {
    RIGID_BODY = "TAGame.RBActor_TA:ReplicatedRBState";
    PAWN_PLAYER = "Engine.Pawn:PlayerReplicationInfo";
    PLAYER_TEAM = "Engine.PlayerReplicationInfo:Team";
    COMPONENT_VEHICLE = "TAGame.CarComponent_TA:Vehicle";
    PLAYER_UNIQUE_ID = "Engine.PlayerReplicationInfo:UniqueId";
    PLAYER_ID = "Engine.PlayerReplicationInfo:PlayerID";
    PLAYER_NAME = "Engine.PlayerReplicationInfo:PlayerName";
    PLAYER_PING = "Engine.PlayerReplicationInfo:Ping";
    PLAYER_LOADOUTS = "TAGame.PRI_TA:ClientLoadouts";
    PLAYER_MATCH_SCORE = "TAGame.PRI_TA:MatchScore";
    THROTTLE = "TAGame.Vehicle_TA:ReplicatedThrottle";
    STEER = "TAGame.Vehicle_TA:ReplicatedSteer";
    HANDBRAKE = "TAGame.Vehicle_TA:bReplicatedHandbrake";
    BOOST_AMOUNT = "TAGame.CarComponent_Boost_TA:ReplicatedBoostAmount";
    BOOST = "TAGame.CarComponent_Boost_TA:ReplicatedBoost";
    COMPONENT_ACTIVE = "TAGame.CarComponent_TA:ReplicatedActive";
    DODGE_TORQUE = "TAGame.CarComponent_Dodge_TA:DodgeTorque";
    DODGES_REFRESHED = "TAGame.Car_TA:DodgesRefreshedCounter";
    DEMOLISH_EXTENDED = "TAGame.Car_TA:ReplicatedDemolishExtended";
    DEMOLISH = "TAGame.Car_TA:ReplicatedDemolish";
    DEMOLISH_GOAL_EXPLOSION = "TAGame.Car_TA:ReplicatedDemolishGoalExplosion";
    PAD_PICKUP = "TAGame.VehiclePickup_TA:NewReplicatedPickupData";
    TEAM_SCORE = "Engine.TeamInfo:Score";
    SECONDS_REMAINING = "TAGame.GameEvent_Soccar_TA:SecondsRemaining";
    OVERTIME = "TAGame.GameEvent_Soccar_TA:bOverTime";
    GAME_STATE = "TAGame.GameEvent_TA:ReplicatedStateName";
    SCORED_ON_TEAM = "TAGame.GameEvent_Soccar_TA:ReplicatedScoredOnTeam";
    MUTATOR_INDEX = "ProjectX.GRI_X:ReplicatedGameMutatorIndex";
    BALL_GRAVITY_SCALE = "TAGame.Ball_TA:ReplicatedBallGravityScale";
    BALL_MAX_SPEED_SCALE = "TAGame.Ball_TA:ReplicatedBallMaxLinearSpeedScale";
    MAX_NUM_JUMPS = "TAGame.Car_TA:MaxNumJumps";
    HEADER_MAP_NAME = "MapName";
    HEADER_BLUE_SCORE = "Team0Score";
    HEADER_ORANGE_SCORE = "Team1Score";
}

stat_consts! {
    (Goal PLAYER_GOALS "TAGame.PRI_TA:MatchGoals"),
    (Assist PLAYER_ASSISTS "TAGame.PRI_TA:MatchAssists"),
    (Save PLAYER_SAVES "TAGame.PRI_TA:MatchSaves"),
    (Shot PLAYER_SHOTS "TAGame.PRI_TA:MatchShots"),
    (Demolition PLAYER_DEMOLITIONS "TAGame.PRI_TA:MatchDemolishes"),
    (EpicSave PLAYER_EPIC_SAVES "TAGame.PRI_TA:MatchEpicSaves"),
    (Clear PLAYER_CLEARS "TAGame.PRI_TA:MatchClears"),
    (Center PLAYER_CENTERS "TAGame.PRI_TA:MatchCenters"),
    (AerialHit PLAYER_AERIAL_HITS "TAGame.PRI_TA:MatchAerialHits"),
    (FirstTouch PLAYER_FIRST_TOUCHES "TAGame.PRI_TA:MatchFirstTouches"),
    (CrossbarHit PLAYER_CROSSBAR_HITS "TAGame.PRI_TA:MatchCrossbarHits"),
    (BicycleHit PLAYER_BICYCLE_HITS "TAGame.PRI_TA:MatchBicycleHits"),
    (JuggleHit PLAYER_JUGGLE_HITS "TAGame.PRI_TA:MatchJuggleHits"),
    (FlipReset PLAYER_FLIP_RESETS "TAGame.PRI_TA:MatchFlipResets"),
    (Demolished PLAYER_TIMES_DEMOLISHED "TAGame.PRI_TA:MatchTimesDemolished"),
}
