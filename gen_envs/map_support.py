## rctrl

from collections import namedtuple, defaultdict

import json
import pickle
import networkx
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

from gen_envs.consts import Ride, XYZ_DELTAS
from gen_envs.openrct2.ride_types import TRACKED_RIDE_TYPES
from gen_envs.construction import construction_requests, export_construction_data, construction_base_prices
from gen_envs.construction_cache import store_construction_data, construction_files_exist

STARTING_SHOPS_VERSION = 1
STARTING_PRICES_VERSION = 1

StartingMap = namedtuple('StartingMap', 'starting_map map_dy map_dx paths rides shops size_y size_x all_owned_positions total_num_rides occupied_map objective_num_months objective_num_guests free_park_entry zs owned_map no_money water_heights surface_owned objective_type objective_currency bad_paths ride_prices shops_version construction_data prices_version', defaults=[0, None, 0])


def get_ride_type_index_for_game_ride_type(ride_types, game_ride_type, ride_entry_name=''):
    generic_index = -1
    for ride_types_index, ride_data in enumerate(ride_types):
        if ride_data.name in TRACKED_RIDE_TYPES or game_ride_type != ride_data.game_ride_type:
            continue
        if ride_data.name not in ['RIDE_TYPE_FOOD_STALL', 'RIDE_TYPE_DRINK_STALL', 'RIDE_TYPE_SHOP'] or ride_entry_name == '' or ride_entry_name == ride_data.shop_name:
            return ride_types_index
        # Prefer a specific shop definition when available; otherwise the
        # generic type represents any named shop of this game ride type.
        if ride_data.shop_name == '':
            generic_index = ride_types_index
    return generic_index


def get_starting_shops(message, ride_types, dy, dx, occupied_map):
    shops = {}
    for shop in message.get('shops', []):
        x, y, z = int(shop['x'])-dx, int(shop['y'])-dy, int(shop['z'])
        occupied_map[y, x] = 1

        ride_types_index = get_ride_type_index_for_game_ride_type(ride_types, int(shop['ride_type']), shop['entry_name'])
        if ride_types_index == -1:
            continue

        ent_price = int(shop['price'])
        default_price = ride_types[ride_types_index].default_price
        #assert default_price > 0, f"Default price is zero for ride type {ride_types_index} {ride_types[ride_types_index].name}"
        if default_price == 0:
            price = 0
        else:
            price = ent_price / (default_price * 10)
        print(f"get_starting_map::shop ride_type {ride_types_index} ent_price {ent_price} default_price {default_price} normalized price {price}")
        #input()

        entry_name = shop['entry_name']
        ride_index = int(shop['ride_index'])
        #print('get_starting_map::shop', shop['price'], price)
        shops[ride_index] = Ride(entrance_pos=(y, x, z), exit_pos=None, ride_type=ride_types_index, price=price, entrance_dir=0, exit_dir=0, track_dir=-1, entry_name=entry_name)
        #print("Shop found at", (x, y), x+dx, y+dy, "with type", self.ride_types[ride_type])

    return shops


def save_starting_map(starting_map, filename):
    # Workers may refresh the same cache concurrently. Readers must see a
    # complete pickle, even while another worker is writing its replacement.
    if starting_map is not None:
        starting_map = starting_map._replace(
            construction_data=store_construction_data(starting_map.construction_data, filename))
    with TemporaryDirectory(dir=Path(filename).parent) as temp_dir:
        temp_path = Path(temp_dir) / 'starting_map.pkl'
        with temp_path.open('wb') as f:
            pickle.dump(starting_map, f)
        temp_path.replace(filename)
    return starting_map


def load_starting_map(filename):
    with open(filename, 'rb') as f:
        starting_map = pickle.load(f)
    if starting_map.prices_version != STARTING_PRICES_VERSION:
        raise ValueError(f'Unsupported cached price format in {filename}; regenerate the starting map')
    data = starting_map.construction_data
    if data is not None and not construction_files_exist(data, filename):
        return starting_map._replace(construction_data=None)
    return starting_map


def refresh_starting_map_shops(bridge, park_filename, starting_map, ride_types):
    bridge.send_park(park_filename)
    bridge.send_action("load_objects")
    message = json.loads(bridge.send_action("get_starting_map_info"))
    occupied_map = starting_map.occupied_map.copy()
    shops = get_starting_shops(message, ride_types, starting_map.map_dy, starting_map.map_dx, occupied_map)
    all_owned_positions = [(y, x) for y, x in starting_map.all_owned_positions if not occupied_map[y, x]]
    return starting_map._replace(shops=shops, occupied_map=occupied_map, all_owned_positions=all_owned_positions, shops_version=STARTING_SHOPS_VERSION)


def get_starting_map_from_park(bridge, park_filename, minimal_map_size, ride_types, random_invalid_rides):
    assert bridge.bound
    
    print("Loading starting map for", park_filename)
    bridge.send_park(park_filename)
    #if random_invalid_rides:
    bridge.send_action("load_objects")
    message = bridge.send_action("get_starting_map_info")
    message = json.loads(message)

    assert 'positions' in message, f"Message does not contain 'positions'. Contains: {message.keys()}"

    xs, ys = [], []
    for coord in message['positions']:
        xs.append(int(coord['x']))
        ys.append(int(coord['y']))
    for entrance in message['park_entrances']:
        xs.append(int(entrance['x']) // 32)
        ys.append(int(entrance['y']) // 32)
    
    min_xs, min_ys, max_xs, max_ys = min(xs), min(ys), max(xs), max(ys)
    size_y, size_x = max_ys-min_ys+1, max_xs-min_xs+1

    size_y = max(size_y, minimal_map_size[0])
    size_x = max(size_x, minimal_map_size[1])

    dx, dy = min_xs, min_ys
    #print("park size from owned positions:", size_y, size_x, "delta", dy, dx)

    occupied_map = np.zeros((size_y, size_x), dtype=bool)
    
    rides = defaultdict(list)
    total_num_rides = 0
    for entrance in message.get('ride_entrances', []):
        if entrance['entrance_type'] == 'entrance':
            total_num_rides += 1
        x, y, z = int(entrance['x'])-dx, int(entrance['y'])-dy, int(entrance['z'])
        occupied_map[y, x] = 1

        ride_types_index = get_ride_type_index_for_game_ride_type(ride_types, int(entrance['ride_type']))
        if ride_types_index == -1:
            continue
        
        ent_price = int(entrance['price'])
        default_price = ride_types[ride_types_index].default_price
        price = ent_price / (default_price * 10) if default_price != 0 else 0
        print(f"get_starting_map::entrance ride_type {ride_types_index} ent_price {ent_price} default_price {default_price} normalized price {price}")
        
        ride_index = int(entrance['ride_index'])
        entrance_type = entrance['entrance_type']
        direction = int(entrance['direction'])
        rides[ride_index].append((entrance_type, ride_types_index, price, direction, y, x, z))

    rides2 = {}
    for ride_index, (pos1, pos2) in rides.items():
        assert pos1[0] in ['entrance', 'exit']
        if pos1[0] == 'entrance':
            entrance_pos, exit_pos = pos1[-3:], pos2[-3:]
            entrance_dir, exit_dir = pos1[3], pos2[3]
        else:
            entrance_pos, exit_pos = pos2[-3:], pos1[-3:]
            entrance_dir, exit_dir = pos2[3], pos1[3]
        #print(f"Ride (index {ride_index}) with entrance {entrance_pos}, exit {exit_pos}, type {pos1[1]}")
        ride_types_index, price = pos1[1], pos1[2]
        rides2[ride_index] = Ride(entrance_pos, exit_pos, ride_types_index, price, entrance_dir=entrance_dir, exit_dir=exit_dir, track_dir=-1)
    
    shops = get_starting_shops(message, ride_types, dy, dx, occupied_map)
    total_num_rides += len(message.get('shops', []))

    #all_ride_positions = set()
    for ride_pos in message.get('ride_positions', []):
        x, y, z = int(ride_pos['x'])-dx, int(ride_pos['y'])-dy, int(ride_pos['z'])
        ride_index = int(ride_pos['ride_index'])
        if y < 0 or x < 0:
            continue
        #all_ride_positions.add((y, x))
        if 'ride_type' not in ride_pos:
            print("no ride type in message?", ride_pos)
        occupied_map[y, x] = 1

        if ride_index not in rides2:
            continue
        rides2[ride_index].positions.append((y, x))
        
        track_dir = int(ride_pos['track_dir'])
        rides2[ride_index].track_dir = track_dir
        #print("Setting track dir for ride", ride_index, "to", track_dir)
        #assert y > 0 and x > 0, (y, x)
    
    zs = np.zeros((size_y, size_x))
    water_heights = np.zeros((size_y, size_x))
    all_owned_positions = set()
    owned_map = np.zeros((size_y, size_x), dtype=bool)
    surface_owned = np.zeros((size_y, size_x), dtype=bool)
    for pos in message['positions']:
        x, y = int(pos['x'])-dx, int(pos['y'])-dy
        #if y < 0 or x < 0:
        #    continue
        if "water_height" in pos:
            water_height = int(pos['water_height'])
            water_heights[y, x] = water_height
        all_owned_positions.add((y, x))
        if 0 <= y < zs.shape[0] and 0 <= x < zs.shape[1]:
            owned_map[y, x] = 1
            zs[y, x] = int(pos['z'])
        surface_owned[y, x] = bool(pos['surface_owned'])

    for ride_index, ride in rides2.items():
        assert len(ride.positions) > 0, f"No ride positions for ride index {ride_index} and type {ride.ride_types_index}"
    
    paths = []
    assert 'paths' in message, f"Message does not contain 'paths'. Contains: {message.keys()}"
    for path in message['paths']:
        x, y = int(path['x'])-dx, int(path['y'])-dy
        paths.append((y, x, int(path['queue']), round(path['z'] / 1000, 3), bool(path['is_sloped'])))
        occupied_map[y, x] = 1
        #print("path", path, "->", (y, x, zs[y, x], path['z'], int(path['queue']), bool(path['is_sloped'])))
    assert len(paths) > 0, f"No paths found in {park_filename}."

    # remove paths not reachable from the park entrance
    path_graph = networkx.Graph()
    park_entrances = []
    offset_y, offset_x = dy, dx
    for entrance in message['park_entrances']:
        entrance_y, entrance_x, entrance_z = int(entrance['y']), int(entrance['x']), entrance['z']
        entrance = (entrance_y // 32 - dy, entrance_x // 32 - dx, round(entrance_z / 1000, 3))
        #print("entrance", entrance)
        path_graph.add_node(entrance)
        park_entrances.append(entrance)
        occupied_map[entrance[0], entrance[1]] = 1
    for py, px, queue, pz, is_sloped in paths:
        #print("path", py, px)
        path_graph.add_node((py, px, pz))
        for dy, dx, dz in XYZ_DELTAS:
            dz *= (8/1000)*2
            ny, nx, nz = py+dy, px+dx, round(pz+dz, 3)
            if (ny, nx, nz) in path_graph:
                path_graph.add_edge((py, px, pz), (ny, nx, nz))
                #print(" adding edge", (py, px, pz), "<->", (ny, nx, nz))
    
    # check if each path is connected to entrance
    bad_paths = []
    for py, px, queue, pz, is_sloped in list(paths):
        for entrance in park_entrances:
            if networkx.has_path(path_graph, entrance, (py, px, pz)):
                #print(f"path x {px+offset_x}, y {py+offset_y}, z {pz}", f"({py, px, pz}) is connected to entrance", entrance, "through:")
                route = networkx.shortest_path(path_graph, entrance, (py, px, pz))
                #for y, x, z in route:
                #    print(f"   x {x+offset_x}, y {y+offset_y}, z {z}")
                break
        else:
            #print(f"*** NOT CONNECTED: path x {px+offset_x}, y {py+offset_y}, z {pz} ({py, px, pz}) is not connected to ANY entrance ***")
            occupied_map[py, px] = 1
            paths.remove((py, px, queue, pz, is_sloped))
            bad_paths.append((py, px, pz))

    dy, dx = offset_y, offset_x

    objective_num_months = int(message['objective_num_months'])
    objective_num_guests = int(message['objective_num_guests'])
    objective_type = int(message['objective_type'])
    objective_currency = int(message['objective_currency'])
    free_park_entry = bool(message['free_entry'])
    no_money = bool(message['no_money'])

    all_owned_positions = [(y, x) for y in range(size_y) for x in range(size_x) if owned_map[y, x] and not occupied_map[y, x]]
    requests = construction_requests(ride_types, size_y, size_x)
    construction_data = export_construction_data(bridge, requests)
    ride_prices = construction_base_prices(construction_data, ride_types)

    return StartingMap(None, dy, dx, paths, rides2, shops, size_y, size_x, all_owned_positions, total_num_rides, occupied_map, objective_num_months, objective_num_guests, free_park_entry, zs, owned_map, no_money=no_money, water_heights=water_heights, surface_owned=surface_owned, objective_type=objective_type, objective_currency=objective_currency, bad_paths=bad_paths, ride_prices=ride_prices, shops_version=STARTING_SHOPS_VERSION, construction_data=construction_data, prices_version=STARTING_PRICES_VERSION)
