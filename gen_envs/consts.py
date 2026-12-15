## rctrl

from collections import namedtuple

Objective = namedtuple('Objective', ['type', 'num_guests', 'num_months', 'currency'])

PRICE_BINS = [0.5, 1.0, 1.5] # multipliers of default price
QUEUE_LINE_LENGTH_BINS = [5, 10, 15]
QUEUE_TILE_ALLOWANCES = [1, 2, 3]
# GBP per tile, including furniture: training-scenario 95th percentiles.
# These mask allowances are estimates; the planned layout is priced locally before construction.
PATH_COST_ALLOWANCE = 37.0
QUEUE_COST_ALLOWANCE = 47.0
PATH_TILE_ALLOWANCE = 5

MODES = {
    "build": 0,
    "marketing": 1,
    "price_change": 2,
    "hire": 3,
    "fire": 4,
    #"replace_ride": 5,
}

MODE_ACTIONS = {
    "no-op": 0,
    "apply": 1,
}

MARKETING_CAMPAIGN_TYPES = ("ride_advertising", "park_advertising", "free_ride")
MARKETING_CAMPAIGN_IDS = (5, 4, 1)
MARKETING_CAMPAIGN_WEEKS = 4
# Full campaign costs in OpenRCT2 money units (10 units per GBP), in type order.
MARKETING_CAMPAIGN_COSTS = tuple(MARKETING_CAMPAIGN_WEEKS * weekly_cost for weekly_cost in (2000, 3500, 500))
PARK_ADVERTISING = MARKETING_CAMPAIGN_TYPES.index("park_advertising")

def mode_to_str(mode):
    for k, v in MODES.items():
        if v == mode:
            return k
    return "unknown"

MAX_VALUE = 5

STAFF_TYPES = {
    "handyman": 0,
    "mechanic": 1,
    "security": 2,
    "entertainer": 3,
}

sign = lambda x: x and (1 if x >= 0 else -1)

Park = namedtuple('Park', 'filename starting_map curriculum_num saved_fname')

class Ride: # used in rct env
    cur_id = 0
    def __init__(self, entrance_pos, exit_pos, ride_type, price, entrance_dir, exit_dir, track_dir, positions=None, ride_pos=None, all_positions=None, entry_name="default", ride_index=-1, track_path=None, built_day=0):
        self.entrance_pos = entrance_pos
        assert len(entrance_pos) == 3, entrance_pos #and entrance_pos[-1] > 0
        self.exit_pos = exit_pos
        assert exit_pos is None or len(exit_pos) == 3, exit_pos
        self.ride_types_index = ride_type
        self.price = price
        self.positions = positions if positions is not None else []
        self.entrance_dir = entrance_dir
        self.exit_dir = exit_dir
        self.track_dir = track_dir
        self.ride_pos = ride_pos
        self.all_positions = all_positions
        self.entry_name = entry_name
        assert ride_index is not None
        self.ride_index = ride_index
        self.track_path = track_path
        self.built_day = built_day
        self.num_marketing_campaigns = 0
        self.marketing_pct = 0
        self.free_ride_marketing_pct = 0
        self.price_change_pending = False

        self.id = Ride.cur_id
        Ride.cur_id += 1

    def __str__(self):
        return f"Ride(id={self.id}, ride_type_index={self.ride_types_index}, entrance_pos={self.entrance_pos}, exit_pos={self.exit_pos}, price={self.price}, entrance_dir={self.entrance_dir}, exit_dir={self.exit_dir}, track_dir={self.track_dir}, track_path={self.track_path})"

    def __repr__(self):
        return self.__str__()

    def __hash__(self):
        return hash((tuple(self.entrance_pos), tuple(self.exit_pos), self.ride_types_index))

WORKER_TYPES = ['mechanic', 'entertainer', 'handyman', 'security']

PATH, QUEUE, RIDE_ENTRANCE, SHOP = 1, 2, 3, 4
ELEMENT_TYPES = [PATH, RIDE_ENTRANCE] #, QUEUE, RIDE_ENTRANCE, SHOP]
XY_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
XYZ_DELTAS = [(y, x, z_delta) for y, x in XY_DELTAS for z_delta in [1, 0, -1]]
XY_DELTAS_WITH_DIAGONAL = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

MIN_RIDE_HEIGHT, MAX_RIDE_HEIGHT = 5, 100

NUM_TICKS_PER_MONTH = 16383
NUM_TICKS_PER_WEEK = NUM_TICKS_PER_MONTH // 4
VISIT_COUNT_SAMPLE_INTERVAL = 32
VALUES_HISTORY_WEEKS = 12
RECENT_PATH_VISIT_WINDOW_DAYS = 30.0
