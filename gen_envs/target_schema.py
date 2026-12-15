## rctrl

CONSTRAINT_TARGET_NAMES = {
    "diversity": "ride_type_evenness",
    "staff": "staff_intensity",
    "thrill": "thrill_ride_frac",
    "litter": "litter",
    "build_pace": "build_pace",
    "marketing_pace": "marketing_pace",
    "guest_happiness": "avg_happiness",
    "pricing": "pricing",
}
CONSTRAINT_MODES = { c: (f"low_{c}", f"high_{c}") for c in CONSTRAINT_TARGET_NAMES }
CONSTRAINT_DAYS_FRACTION_FIELDS = {
    **dict.fromkeys(CONSTRAINT_MODES, "objective_days_fraction"),
    "staff": "staff_days_fraction",
    "diversity": "evenness_days_fraction",
}
MODE_NAMES = frozenset(m for modes in CONSTRAINT_MODES.values() for m in modes)
# This order defines the coeffs observation layout and checkpoint contract.
IN_STATE_TARGET_NAMES = (
    "ride_type_evenness",
    "staff_intensity",
    "thrill_ride_frac",
    "litter",
    "build_pace",
    "marketing_pace",
    "avg_happiness",
    "pricing",
)
TARGET_INDICES = { target_name: index for index, target_name in enumerate(IN_STATE_TARGET_NAMES) }
BASE_TARGET_NAMES = ["num_guests", "monthly_ride_income"]
COEFF_TARGET_BLOCK_COUNT = 2 # high-active flags + low-active flags

EXCLUDED_OBSERVATION_METRICS = frozenset({
    'pct_guests_left_park_delta_per_day',
    'park_rating_delta',
    'num_guests_delta',
    'profit_delta',
    'num_guests_left_park',
    'pct_guests_left_park_of_total',
    'num_guests_left_park_delta_per_day',
    'ride_type_coverage',
    'ride_type_tv',
    'mean_price_multiplier',
    'queue_congestion_max',
    'shop_coverage_nw',
    'shop_coverage_ne',
    'shop_coverage_sw',
    'shop_coverage_se',
})

# configurations sampled during training and standard evaluation.
CONFIG_NAMES = (
    "base",
    *(f"base+{mode}" for modes in CONSTRAINT_MODES.values() for mode in modes),
)

def get_config_targets(config_name):
    if config_name == "baseline":
        config_name = "base"
    return tuple(config_name.split("+"))

def get_constraint_targets(mode):
    if mode not in MODE_NAMES:
        raise ValueError(f"Unknown constraint mode: {mode}")
    _, family = mode.split("_", 1)
    return CONSTRAINT_TARGET_NAMES[family]

def mode_target_value(mode):
    if mode not in MODE_NAMES:
        raise ValueError(f"Unknown constraint mode: {mode}")
    direction, _ = mode.split("_", 1)
    return float(direction == "high")

def config_target_names(config_name):
    target_names = []
    for mode in get_config_targets(config_name):
        names = BASE_TARGET_NAMES if mode == "base" else (get_constraint_targets(mode),)
        for target_name in names:
            if target_name not in target_names:
                target_names.append(target_name)
    return tuple(target_names)

class Target:
    def __init__(self, name, min_val, max_val, uncapped=False, terminal_only=False, in_state=False, maximize=False, discounted=False, reward_on_win=False, norm_func=None):
        self.name = name
        self.min_val = min_val
        self.max_val = max_val
        self.active = False
        self.uncapped = uncapped
        self.terminal_only = terminal_only
        self.in_state = in_state
        self.maximize = maximize

        self.cur_value = None
        self.goal_value = None
        self.discounted = discounted
        self.reward_on_win = reward_on_win
        self.norm_func = norm_func
        if norm_func is None:
            self.norm_func = lambda x: x

    def __getstate__(self):
        return {
            "name": self.name,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "active": self.active,
            "uncapped": self.uncapped,
            "terminal_only": self.terminal_only,
            "in_state": self.in_state,
            "maximize": self.maximize,
            "cur_value": self.cur_value,
            "goal_value": self.goal_value,
            "discounted": self.discounted,
            "reward_on_win": self.reward_on_win,
        }

    def __setstate__(self, d):
        self.name = d["name"]
        self.min_val = d["min_val"]
        self.max_val = d["max_val"]
        self.active = d["active"]
        self.uncapped = d["uncapped"]
        self.terminal_only = d["terminal_only"]
        self.in_state = d["in_state"]
        self.maximize = d["maximize"]
        self.cur_value = d["cur_value"]
        self.goal_value = d["goal_value"]
        self.discounted = d["discounted"]
        self.reward_on_win = d["reward_on_win"]
        self.norm_func = lambda x: x
