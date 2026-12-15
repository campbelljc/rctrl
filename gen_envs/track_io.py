## rctrl

import os, statistics, math, shutil
from glob import glob
from pprint import pprint
from collections import defaultdict
from functools import cached_property

import dill
import numpy as np
np.set_printoptions(linewidth=200)
from paths import SlurmTqdm as tqdm
import scipy.stats as st
from tabulate import tabulate

from .geo import *
from .openrct2 import *

class Track:
    @cached_property
    def layout(self):
        """Coaster tile offsets and bounds relative to the first track tile."""
        positions = np.asarray(self.coords + [self.entrance.pt, self.exit.pt], dtype=np.int64)
        relative = positions - positions[0]
        relative.flags.writeable = False
        return relative, relative.min(axis=0), relative.max(axis=0)

# http://freerct.github.io/RCTTechDepot-Archive/trackQualifier.html
def get_elmt_mapping():
    # determine range of elements.
    
    vangle_starts = set()
    vangle_ends = set()
    bank_starts = set()
    bank_ends = set()
    types = set()
    
    lengths = set()
    xs, ys, zs = set(), set(), set()
    
    elmts = {}
    cur_num = 1
    for seg_num, seg_name in enumerate(SEGMENTS):
        if seg_name in BLACKLIST:
            continue
        if "COVERED" in seg_name:
            continue
        
        track_def = TRACK_DEFINITIONS[seg_num]
        if track_def.type not in WOODEN_ROLLER_COASTER_RTD["EnabledTrackPieces"]:
            continue
        
        types.add(track_def.type)
        bank_ends.add(track_def.bank_end)
        bank_starts.add(track_def.bank_start)
        vangle_ends.add(track_def.vangle_end)
        vangle_starts.add(track_def.vangle_start)
        
        blocks = TRACK_BLOCKS[seg_num]
        lengths.add(len(blocks)-1)
        for block in blocks:
            if block == TRACK_BLOCK_END:
                continue
            #if abs(block.x//32) >= 5 or abs(block.y//32) >= 5 or block.z//8 >= 7:
            #    #print(seg_name)
            #    continue
            xs.add(block.x//32)
            ys.add(block.y//32)
            zs.add(block.z//8)
        
        if seg_name == "ELEM_BRAKES":
            for brake_speed in range(1, 16):
                if (seg_num, brake_speed) not in elmts:
                    elmts[(seg_num, brake_speed)] = cur_num
                    cur_num += 1
            continue
        
        seg_flag = 0 
        if seg_name == "ELEM_END_STATION":
            seg_flag = 1<<3
        
        if (seg_num, seg_flag) not in elmts:
            elmts[(seg_num, seg_flag)] = cur_num
            cur_num += 1
        #elmts.add((seg_num, seg_flag))
        
        track_flags = TRACK_FLAGS[seg_num]
        if (track_flags & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL) and not (track_flags & TRACK_ELEM_FLAG_CURVE_ALLOWS_LIFT) and not (track_flags & TRACK_ELEM_FLAG_DOWN) and not (track_flags & TRACK_ELEM_FLAG_IS_STEEP_UP):
            if (seg_num, CHAIN_LIFT_FLAGS) not in elmts:
                elmts[(seg_num, CHAIN_LIFT_FLAGS)] = cur_num
                cur_num += 1
            #elmts.add((seg_num, CHAIN_LIFT_FLAGS))
    
    '''
    elmts = set()
    for track in tracks:
        for seg_num, seg_flags in track.elements:
            if "BRAKES" in SEGMENTS[seg_num]:
                elmts.add((seg_num, seg_flags))
            elif TRACK_FLAGS[seg_num] & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL:
                elmts.add((seg_num, CHAIN_LIFT_FLAGS))
                elmts.add((seg_num, 0))
            else:
                elmts.add((seg_num, 0))
        #elmts.update([el for el in track.elements])
    '''
    
    print("Alphabet length:", len(elmts))
    
    #for (seg_num, seg_flags), i in elmts.items():
    #    print(i, SEGMENTS[seg_num], seg_flags)
    #print("bank", len(bank_ends))
    #print(len(bank_starts))
    #print("vangle", len(vangle_ends))
    #print(len(vangle_starts))
    #print("types", len(types), types)
    #print("lengths", len(lengths), lengths)
    #print("xs", len(xs), xs)
    #print("ys", len(ys), ys)
    #print("zs", len(zs), zs)
    #elmt_mapping = dict(enumerate(list(elmts)))
    #elmt_mapping = {v: k+1 for k, v in elmt_mapping.items()} # k=0 -> k=1
    #return elmt_mapping
    return elmts

'''
def get_element_tuple_mapping():
    type_mapping, type_c = {}, 0
    vangle_mapping, vangle_c = {}, 0
    bank_mapping, bank_c = {}, 0
    
    elmts, elmt_tuples = [], []
    for seg_num, seg_name in enumerate(SEGMENTS):
        if seg_name in BLACKLIST:
            continue

        track_def = TRACK_DEFINITIONS[seg_num]
        if track_def.type not in WOODEN_ROLLER_COASTER_RTD["EnabledTrackPieces"]:
            continue
        
        if track_def.type not in type_mapping:
            type_mapping[track_def.type] = type_c
            type_c += 1
        if track_def.vangle_start not in vangle_mapping:
            vangle_mapping[track_def.vangle_start] = vangle_c
            vangle_c += 1
        if track_def.vangle_end not in vangle_mapping:
            vangle_mapping[track_def.vangle_end] = vangle_c
            vangle_c += 1
        if track_def.bank_start not in bank_mapping:
            bank_mapping[track_def.bank_start] = bank_c
            bank_c += 1
        if track_def.bank_end not in bank_mapping:
            bank_mapping[track_def.bank_end] = bank_c
            bank_c += 1
        
        blocks = np.zeros((6, 9, 7), dtype=bool)
        for k, block in enumerate(TRACK_BLOCKS[seg_num]):
            if block == TRACK_BLOCK_END:
                break
            
            rot = Point(-block.x//32, -block.y//32) #.Rotate(cur_v.direction) ???
            rot.z = block.z//8
            
            
            x, y = rot.x+1, rot.y+4
            #print(x, rot.x, y, rot.y, seg_name)
            # x -> [-1, 0, 1, 2, 3, 4]
            # y -> [-4, -3, -2, -1, 0, 1, 2, 3, 4]
            if rot.z > 6 or x > 5 or y > 8 or rot.z <= 0 or x <= 0 or y <= 0:
                continue
            #assert x >= 0
            #assert y >= 0
            blocks[x, y, rot.z] = 1
            
            #clearance_z = block.clearanceZ + 3*8
            #clearance_z = floor2(clearance_z, 1)//8 + base_z
        #blocks = np.reshape(blocks, (6*9*7,))
        
        flags = [0]
        if TRACK_FLAGS[seg_num] & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL:
            flags.append(1)
                
        for flag in flags:
            elmts.append((seg_num, flag*CHAIN_LIFT_FLAGS + 4))
            
            #type_arr = np.zeros(9, dtype=bool)
            #vangle_end_arr = np.zeros(7, dtype=bool)
            #vangle_start_arr = np.zeros(7, dtype=bool)
            #bank_end_arr = np.zeros(3, dtype=bool)
            #bank_start_arr = np.zeros(3, dtype=bool)
            #flag_arr = np.zeros(2, dtype=bool)
            
            indices = type_mapping[track_def.type], vangle_mapping[track_def.vangle_end], vangle_mapping[track_def.vangle_start], bank_mapping[track_def.bank_end], bank_mapping[track_def.bank_start], flag, blocks
            
            mask = np.zeros((9,7,7,3,3,2,6,9,7), dtype=bool)
            mask[indices] = True
            
            #type_arr[type_mapping[track_def.type]] = 1
            #vangle_end_arr[vangle_mapping[track_def.vangle_end]] = 1
            #vangle_start_arr[vangle_mapping[track_def.vangle_start]] = 1
            #bank_end_arr[bank_mapping[track_def.bank_end]] = 1
            #bank_start_arr[bank_mapping[track_def.bank_start]] = 1
            #flag_arr[flag] = 1
            
            elmt_tuples.append(indices)
    #print(elmt_tuples[-1].shape)
    #input()
    elmt_mapping = dict(enumerate(list(elmts)))
    elmt_mapping = {v: k+1 for k, v in elmt_mapping.items()} # k=0 -> k=1
    return elmt_mapping, elmt_tuples, vangle_mapping, bank_mapping
'''

def get_upward_starting_tracks(tracks):
    upward_tracks = []
    for track in tracks:
        for elmt in track.elements[:3+5]:
            track_def = TRACK_DEFINITIONS[elmt[0]]
            #ts = TS_MAP[SEGMENTS[elmt[0]]]
            #if ts['OutputDegree'] in [TRACK_DOWN_25, TRACK_DOWN_60, TRACK_DOWN_90]:
            if track_def.vangle_end in [TRACK_SLOPE_DOWN_25, TRACK_SLOPE_DOWN_60, TRACK_SLOPE_DOWN_90]:
                break
        else:
            upward_tracks.append(track)
    print("Upward tracks:", len(upward_tracks))
    return upward_tracks

def get_sequences(tracks):
    from collisions import CollisionData, get_collision_for_segment
    
    seq_size = 10
    
    seqs = []
    for track in tqdm(tracks):
        for i in range(1, len(track.elements)-seq_size):
            seq = track.elements[i:i+seq_size]
            assert len(seq) == seq_size
            # check input angle and banking
            track_def = TRACK_DEFINITIONS[seq[0][0]]
            if track_def.vangle_start != TRACK_SLOPE_NONE or track_def.bank_start != TRACK_BANK_NONE:
                continue
            seqs.append(seq)
    print(len(seqs))
    return seqs

def get_starting_sequences(tracks, max_size):
    from collisions import CollisionData, get_collision_for_segment
    start_point = Point(max_size//4, max_size//4, 0)
    
    dists = defaultdict(int)
    sequences = defaultdict(int)
    all_seqs = []
    for track in tracks:
        col_data = CollisionData.new(Point.from_Point(start_point))
        
        stations = [
            (SEGMENT_NUMS["ELEM_BEGIN_STATION"], 0),
            (SEGMENT_NUMS["ELEM_MIDDLE_STATION"], 0),
            (SEGMENT_NUMS["ELEM_END_STATION"], 8),
        ]
        for elmt in stations:
            col_data = get_collision_for_segment(elmt, col_data, stop_early=True, copy=True, verbose=False)
        
        collided = False
        elmts = []
        for elmt in track.elements[1:10]:
            seg_name = SEGMENTS[elmt[0]]
            if "STATION" in seg_name or "BRAKES" in seg_name:
                collided = True
                break
            new_col_data = get_collision_for_segment(elmt, col_data, stop_early=True, copy=True, verbose=False)
            if new_col_data.collided:
                collided = True
                break
            PADDING = 2
            if new_col_data.v.pt.x-PADDING <= 0 or new_col_data.v.pt.x+PADDING >= max_size or new_col_data.v.pt.y-PADDING <= 0 or new_col_data.v.pt.y+PADDING >= max_size or new_col_data.v.pt.z < 0:
                break
            #elmts.append((seg_name, elmt[1]))
            elmts.append(elmt) #(seg_name, elmt[1]))
            col_data = new_col_data
        if collided:
            continue
        assert len(elmts) > 0, new_col_data.v.pt
        # get distance from center.
        dx, dy = col_data.v.pt.x, col_data.v.pt.y
        dists[(dx, dy)] += 1
        sequences[tuple(elmts)] += 1
        all_seqs.append(elmts)
    
    '''
    lst = list(dists.items())
    lst.sort(key=lambda tup: tup[1])
    pprint(lst)
    lst = list(sequences.items())
    lst.sort(key=lambda tup: tup[1])
    pprint(lst)'''
    return list(sequences), all_seqs

FIELDS = [
    'type',
    'vehicle_type',
    'cost',
    'flags',
    'ride_mode',
    'track_flags',
    'colour_scheme',
    'entrance_style',
    'total_air_time',
    'depart_flags',
    'number_of_trains',
    'number_of_cars_per_train',
    'min_waiting_time',
    'max_waiting_time',
    'operation_setting',
    'max_speed',
    'average_speed',
    'ride_length',
    'max_positive_vertical_g',
    'max_negative_vertical_g',
    'max_lateral_g',
    'inversions',
    'drops',
    'highest_drop_height',
    'excitement',
    'intensity',
    'nausea',
    'upkeep_cost',
    'flags2',
    'vehicle_object_flags',
    'space_required_x',
    'space_required_y',
    'lift_hill_speed',
    'num_circuits',
    'num_track_elements'
]
FIELDS = dict(list(enumerate(FIELDS)))

TYPE_WOODEN_RC = 52
TYPE_MAZE = 20

bad = []
brakes = defaultdict(int)
def load_track(path, ride_type=TYPE_WOODEN_RC, check_ride_type=True):
    #print(path)
    track = Track()
    track.name = path.split('/')[-1].split('.')[0]
    track.elements = []
    track.entrances = []
    track.scenery = []
    with open(path) as f:
        mode = 0
        for i, line in enumerate(f):
            line = line.strip()
            if i < len(FIELDS):
                setattr(track, FIELDS[i], line)
                if FIELDS[i] == 'type':
                    #print(line)
                    if check_ride_type and line != str(ride_type):
                        print(f"Track {track.name} is not a wooden roller coaster, but type {line}. Skipping.")
                        return None
            else: # track elements
                #print(i, line)
                if line.startswith('ENT'):
                    mode = 1
                    continue
                elif 'SCEN' in line:
                    mode = 2
                    continue
                if mode == 1:
                    #print(line)
                    z, d, x, y = line.split(',')
                    track.entrances.append(Vector(Point(int(x), int(y), int(z)), int(d)))
                    #print(z, d, x, y)
                elif mode == 2:
                    track.scenery.append(line.split(','))
                else:
                    if ride_type == TYPE_WOODEN_RC:
                        assert ',' in line
                        seg_num, seg_flag = line.split(',')
                        seg_num, seg_flag = int(seg_num), int(seg_flag)
                        seg_name = SEGMENTS[seg_num]
                    
                        if seg_name == "ELEM_BRAKES":
                            #seg_flag = findNextPowerOf2(seg_flag)
                        
                            for i in range(4, 6+1): # color, color, inverted:
                                if seg_flag & (1 << i):
                                    seg_flag ^= (1 << i)
                        
                            brakes[seg_flag] += 1
                            track.elements.append((seg_num, seg_flag))
                            continue
                        elif 'STATION' in seg_name:
                            seg_flag = 0 if 'END' not in seg_name else 1<<3
                            track.elements.append((seg_num, seg_flag))
                            continue
                    
                        for i in range(4, 6+1): # color, color, inverted:
                            if seg_flag & (1 << i):
                                seg_flag ^= (1 << i)
                    
                        if seg_flag & (1 << 2):
                            seg_flag ^= (1 << 2)
                        
                        if seg_flag & CHAIN_LIFT_FLAGS:
                            track_flags = TRACK_FLAGS[seg_num]
                            #assert track_flags & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL
                            #assert not (track_flags & TRACK_ELEM_FLAG_CURVE_ALLOWS_LIFT)
                            seg_flag = CHAIN_LIFT_FLAGS
                            track_def = TRACK_DEFINITIONS[seg_num]
                            if track_def.vangle_start in [TRACK_SLOPE_DOWN_25, TRACK_SLOPE_DOWN_60, TRACK_SLOPE_DOWN_90] or track_def.vangle_end in [TRACK_SLOPE_DOWN_25, TRACK_SLOPE_DOWN_60, TRACK_SLOPE_DOWN_90]:
                                seg_flag = 0
                    
                        if seg_flag not in [0, 1<<7]:
                            #print(SEGMENTS[seg_num], [i for i in range(8) if seg_flag & (1 << i)])
                            for i in range(1, 6+1):
                                if seg_flag & (1 << i):
                                    seg_flag ^= (1 << i)
                    
                        track.elements.append((seg_num, seg_flag))
                    elif ride_type == TYPE_MAZE:
                        #print(line, line.split(','))
                        x, y, t, d = line.split(',')
                        x, y, t, d = int(x), int(y), int(t), int(d)
                        track.elements.append((x, y, t, d))

        if any(e[0] >= len(SEGMENTS) for e in track.elements):
            print("*** Bad track pieces:", [e[0] for e in track.elements if e[0] > len(SEGMENTS)])
    
    track.excitement = float(track.excitement[:-1] + '.' + track.excitement[-1])
    track.intensity = float(track.intensity[:-1] + '.' + track.intensity[-1])
    track.nausea = float(track.nausea[:-1] + '.' + track.nausea[-1])
    
    if float(track.cost) > 0:
        track.cost = round(350000 - float(track.cost)/10, 2)
    
    #print(track.name, track.cost)
    
    track.block_pieces = []
    track.num_coords = 0
    for seg_num, seg_flags in track.elements:
        seg_name = SEGMENTS[seg_num]
        for piece in TRACK_BLOCK_TO_BLOCK_PIECES[seg_num]:
            action = BLOCK_PIECE_TO_INDEX[piece.to_tuple()]
            track.block_pieces.append(action)
        for piece in TRACK_BLOCKS[seg_num]:
            if piece != TRACK_BLOCK_END:
                track.num_coords += 1

    return track

def save_track(track, name=None, track_dir='/Applications/Games/RollerCoaster Tycoon 2.app/Contents/Resources/drive_c/Program Files/RollerCoaster Tycoon 2/Tracks', run_collisions=True, with_entrances=True):
    track.entrances = []
    if run_collisions:
        from collisions import CollisionData, get_collision_for_segment
        
        col_datas = [CollisionData.new()]
        for elmt in track.elements[:3]:
            col_datas.append(get_collision_for_segment(elmt, col_datas[-1]))

        #vectors = get_vectors(track.elements, k=3)
        # get station elements
        #stations = vectors #[:3]
        diff_x = col_datas[0].v.pt.x - col_datas[-1].v.pt.x
        diff_y = col_datas[0].v.pt.y - col_datas[-1].v.pt.y
        # get direction perpendicular...
        #print(diff_x, diff_y)
        if with_entrances:
            if diff_y != 0:
                track.entrances.append(Vector(Point(100*32, -32, 0), 1))
                track.entrances.append(Vector(Point(101*32, -32, 0), 1))
            else:
                track.entrances.append(Vector(Point(-32, 100*32, 0), 1)) #2*32
                track.entrances.append(Vector(Point(-32, 101*32, 0), 1)) #3*32
    else:
        if with_entrances:
            track.entrances.append(Vector(Point(100*32, -32, 0), 1))
            track.entrances.append(Vector(Point(101*32, -32, 0), 1))
    
    if not os.path.exists(track_dir):
        print("Creating folder", track_dir)
        os.makedirs(track_dir)
    path = f"{track_dir}/{track.name if name is None else name}.td9"
    with open(path, 'w') as f:
        for i, field in FIELDS.items():
            attr = getattr(track, field)
            if type(attr) is float:
                attr = str(attr).replace('.', '')
            f.write(attr + "\n")
        for i, elem in enumerate(track.elements):
            if len(elem) == 3:
                seg_num, seg_name, seg_flag = elem
            else:
                seg_num, seg_flag = elem                
            if SEGMENTS[seg_num] == "ELEM_END_STATION":
                seg_flag = 1<<3
            f.write(f'{seg_num},{seg_flag}\n')
            #if i < len(track.elements)-1:
            #    f.write('\n')
        f.write('ENT\n')
        for i, ent in enumerate(track.entrances):
            f.write(f'{ent.pt.z},{ent.direction},{ent.pt.x},{ent.pt.y}')
            f.write('\n')
        f.write('SCEN\n')
        for i, scen in enumerate(track.scenery):
            f.write(','.join([str(s) for s in scen]))
            if i < len(track.scenery)-1:
                f.write('\n')
    with open(path[:-3]+'.dill', 'wb') as f:
        dill.dump(track, f)
    return path

constraint_dict = defaultdict(set)
def load_tracks(min_track_pieces=0, max_track_pieces=math.inf, check_collisions=False, track_dir=None, grid_model=False, grid_bound=None, load_all=False, piece_based=False, save_filtered=False, elmt_mapping=None):
    tracks = []
    sizes = defaultdict(int)
    
    if track_dir is None:
        #track_dir = "/Users/jcampbell/Projects/Research/tracknet/exported_tracks/exported_no_scenery"
        track_dir = "/Users/jcampbell/Projects/Research/tracknet/journal_wooden_rc_td9_filtered"
    files = sorted(glob(f"{track_dir}/*.td9"))
    print("Total TD9s in directory:", len(files))
    files = tqdm(list(enumerate(files)))
    assert len(files) > 0, f"No track files found in {track_dir}. Please double-check your path."
    
    #send_socket, rcv_socket, rcv_poller = bind_to_app()
    blacklisted = {x: 0 for x in BLACKLIST}
    bad_ct = 0

    filtered_dirname = track_dir.rstrip('/') + "_filtered"
    if check_collisions:
        filtered_dirname += '_col'
    if save_filtered and not os.path.exists(filtered_dirname):
        os.makedirs(filtered_dirname)

    a1, a2, a3, a4, a5, a6 = 0, 0, 0, 0, 0, 0
    seen_track_segments = set()
    for i, path in files:
        if 'untested' in path:
            continue
        #if i > 100: break
        track = load_track(path)
        if 'STATION' not in SEGMENTS[track.elements[0][0]] and 'STATION' not in SEGMENTS[track.elements[-1][0]]:
            print(i, path)
            continue
        while 'STATION' in SEGMENTS[track.elements[-1][0]]:
            track.elements = [track.elements[-1]] + track.elements[:-1]
        #if 'STATION' in SEGMENTS[track.elements[-2][0]]:
        #    track.elements = track.elements[-2:] + track.elements[:-2]
        
        for x in track.elements:
            if SEGMENTS[x[0]] in blacklisted:
                blacklisted[SEGMENTS[x[0]]] += 1
        
        for i in range(len(track.elements)-1):
            constraint_dict[track.elements[i]].add(track.elements[i+1])
        
        elmts = tuple(track.elements)
        if elmts in seen_track_segments:
            bad.append(track)
            a4 += 1
            continue
        seen_track_segments.add(elmts)

        if not load_all and (track.intensity > 2 * track.excitement or track.excitement < 4 or track.intensity > 9):
            bad.append(track)
            a1 += 1
            continue

        if track.num_coords < min_track_pieces or track.num_coords > max_track_pieces:
            bad.append(track)
            a2 += 1
            continue

        bad_elmt = False
        for seg_num, seg_flags in track.elements:
            #print(seg_num, SEGMENTS[seg_num])
            defn = TRACK_DEFINITIONS[seg_num]
            if SEGMENTS[seg_num] in ["ELEM_60_DEG_DOWN_TO_90_DEG_DOWN"] or defn.vangle_start in [TRACK_SLOPE_UP_90, TRACK_SLOPE_DOWN_90] or defn.vangle_end in [TRACK_SLOPE_UP_90, TRACK_SLOPE_DOWN_90]:
                bad_elmt = True
                break
        if bad_elmt:
            bad.append(track)
            a6 += 1
            continue

        track.speeds = []
        if check_collisions or grid_model:
            from collisions import CollisionData, get_collision_for_segment, get_collisions
            
            speeds, gfv, gfl, grids = [], [], [], []
            cc, col_data, pt_dicts = get_collisions(track.elements, speeds=speeds, gfv=gfv, gfl=gfl, grids=grids, verbose=False, stop_early=False, make_grids=grid_model, grid_bound=grid_bound, skip_flat=True, piece_based=piece_based)
            #print(cc)
            track.speeds = speeds
            track.gfv = gfv
            track.gfl = gfl
            track.grids = grids
            track.final_col_data = col_data
            if cc > 0:
                bad_ct+=1
                a3 += 1
                if not load_all:
                    continue
                #print(track.name)
                #for s, seg in enumerate(track.elements):
                #    print(s, SEGMENTS[seg[0]], seg[1])
                #input("collision")
        
        if elmt_mapping is not None:
            bad_track = False
            for i in range(len(track.elements)):
                elmt = track.elements[i]
                if elmt not in elmt_mapping:
                    if (elmt[0], 0) in elmt_mapping:
                        track.elements[i] = (elmt[0], 0)
                    else:
                        bad_track = True
                        break
            if bad_track:
                a5 += 1
                bad.append(track)
                continue

        tracks.append(track)
        sizes[len(track.elements)] += 1
        if save_filtered:
            save_track(track, track_dir=filtered_dirname)
        #'''
    
    #print(len(bad))
    print("Bad ct:", bad_ct)
    
    '''
    for x, y in dict(blacklisted).items():
        if y == 0:
            del blacklisted[x]
    bl = list(blacklisted.items())
    bl.sort(key=lambda tup: tup[1])
    pprint(bl)
    '''
    
    print(a4, a1, a2, a3, a5, a6)
    print("Num tracks:", len(tracks))
    #input("")
    
    #input("Done loading tracks.")
        
    # Graph track lengths.
    #pprint(sizes)
    #sorted_sizes = list(sizes.items())
    #sorted_sizes.sort()
    #plt.plot([s[0] for s in sorted_sizes], [s[1] for s in sorted_sizes])
    #plt.show()
    #print(constraint_dict)
    #input()
    
    assert all(track for track in tracks)
    return tracks, constraint_dict

def sort_tracks(track_dir):
    files = sorted(glob(f"{track_dir}/*.td9"))
    print("Total TD9s in directory:", len(files))
    files = tqdm(list(enumerate(files)))
    
    wooden = []
    for i, path in files:
        track = load_track(path, ride_type=TYPE_MAZE)
        if track is None:
            continue
        wooden.append(path)
        shutil.copy(path, './maze_tracks/park_exports/' + path.split('/')[-1])
        
    print(len(wooden))

def copy_tracks_to_folder(input_dir, output_dir):
    extensions = ['td4', 'td6']
    extensions.extend([x.upper() for x in extensions])
    track_files = []
    for ext in extensions:
        files = []
        for track_file in glob(f"{input_dir}/**/*.{ext}", recursive=True):
            files.append(track_file)
        print(ext, len(files))
        track_files.extend(files)
    print("Num tracks:", len(track_files))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    for track_file in track_files:
        shutil.copy(track_file, output_dir)

def encode_tracks(tracks, window_size, elmt_mapping, grid_model=False, piece_based=False):
    from sklearn.utils.class_weight import compute_class_weight
    
    # determine max length
    max_len = 0
    for track in tracks:
        max_len = max(max_len, len(track.block_pieces) if piece_based else len(track.elements))
    
    #if grid_model:
    #    arr = np.zeros(window_size, dtype=np.byte)
    #    paddings = {'grid': arr, 'chain_lift': arr, 'vangle_start': arr, 'vangle_end': arr, 'bank_start': arr, 'bank_end': arr, 'special_flags': arr, 'brakes': arr, 'num_coords': np.array([0], dtype=np.byte), 'speed': np.array([0], dtype=np.byte), 'end_coords': np.array([0, 0, 0], dtype=np.byte)}
    
    all_elements = []
    for track in tqdm(tracks):
        if grid_model:
            track.encoded_grids = defaultdict(list)
            
            for data in track.grids: # a list, one per track segment.
                for name, arr in data.items(): # a dictionary, one per data type.
                    track.encoded_grids[name].append(arr)
        
        track.encoded_elements = []
        track.encoded_speeds = []
    
        if not grid_model:
            # padding for before window size
            for i in range(window_size):
                track.encoded_elements.append(0)
                track.encoded_speeds.append([0, 0, 0])

        # track elements: (seg_num, seg_flat) -> int
        if piece_based:
            for i, elem in enumerate(track.block_pieces):
                track.encoded_elements.append(elem)
                if len(track.speeds) > 0:
                    track.encoded_speeds.append([track.speeds[i], track.gfv[i], track.gfl[i]])
            
        else:
            for i, elem in enumerate(track.elements):
                assert elem in elmt_mapping, f"Piece {elem} {SEGMENTS[elem[0]]} is not in the mapping!"
                track.encoded_elements.append(elmt_mapping[elem])
                if len(track.speeds) > 0:
                    track.encoded_speeds.append([track.speeds[i], track.gfv[i], track.gfl[i]])
        
        if not grid_model:
            # padding for tracks shorter than < 500
            num_missing = max_len - (len(track.block_pieces) if piece_based else len(track.elements))
            track.encoded_elements = [0] * (num_missing//2) + track.encoded_elements
            track.encoded_elements.extend([0] * (num_missing - num_missing//2))
            track.encoded_speeds = [[0, 0, 0]] * (num_missing//2) + track.encoded_speeds
            track.encoded_speeds.extend([[0, 0, 0]] * (num_missing - num_missing//2))
            
            # padding for after window size
            for i in range(window_size):
                track.encoded_elements.append(0)
                track.encoded_speeds.append([0, 0, 0])
        
        all_elements.extend(track.encoded_elements)
    
    print(list(sorted(list(np.unique(all_elements)))))
    print(list(range(max(all_elements)+1)))
    
    range_start = 1 if 0 not in all_elements else 0
    class_weights = compute_class_weight(class_weight='balanced', classes=range(range_start, max(all_elements)+1), y=all_elements)
    print(len(class_weights))
    if 0 not in all_elements:
        class_weights = [0] + list(class_weights)
    print(len(class_weights))
    return class_weights

def get_train_test_split(encoded_tracks, window_size, speed=False, grid_model=False):
    train_xs, train_ys, val_xs, val_ys, test_xs, test_ys = [], [], [], [], [], []
    train_speed_xs, val_speed_xs, test_speed_xs = [], [], []
    train_pct = 0.7
    train_ind = (0, len(encoded_tracks) * train_pct)
    val_pct = 0.15
    val_ind = (train_ind[1], train_ind[1] + (len(encoded_tracks) * val_pct))
    #test_pct = 0.3
    test_ind = (val_ind[1], len(encoded_tracks))

    #if grid_model:
    #    train_xs_parts, val_xs_parts, test_xs_parts = [], [], []
    if grid_model:
        num_arrays = len(encoded_tracks[0].encoded_grids)
        train_xs, val_xs, test_xs = [[] for i in range(num_arrays)], [[] for i in range(num_arrays)], [[] for i in range(num_arrays)]
        for t, track in tqdm(enumerate(encoded_tracks)):
            if t < train_ind[1]:
                xs, xss, ys = train_xs, train_speed_xs, train_ys
            elif t < val_ind[1]:
                xs, xss, ys =   val_xs,   val_speed_xs,   val_ys
            else:
                xs, xss, ys =  test_xs,  test_speed_xs,  test_ys
            
            #assert len(track.encoded_elements) == len(track.encoded_grids['brakes']), f"{t}, {len(track.encoded_elements)}, {len(track.encoded_grids['brakes'])}"
            for i in range(1, len(track.encoded_elements)):
                for n, name in enumerate(track.encoded_grids): # each data type...n=0,name='grid';n=1,name='chain'
                    x = track.encoded_grids[name][i-1] #[i-window_size : i]   # 16 lists of 10 lists
                    #assert len(x) == window_size, f"{x}-{len(x)}"
                    xs[n].append(x)
                y = track.encoded_elements[i]  # 10
                ys.append(y)
    else:
        for t, track in tqdm(enumerate(encoded_tracks)):
            if t < train_ind[1]:
                xs, xss, ys = train_xs, train_speed_xs, train_ys
            elif t < val_ind[1]:
                xs, xss, ys = val_xs, val_speed_xs, val_ys
            else:
                xs, xss, ys = test_xs, test_speed_xs, test_ys
        
            for i in range(window_size, len(track.encoded_elements)):
                x = track.encoded_elements[i-window_size : i]   # 16 lists of 10 lists
                #print(len(x))
                y = track.encoded_elements[i]  # 10
                #print(len(y))
                #input()
                if hasattr(track, 'encoded_speeds'):
                    z = track.encoded_speeds[i-window_size : i]
                    xss.append(z)
                assert len(x) == window_size
                #assert len(z) == window_size
            
                xs.append(x)
                ys.append(y)
    
    #print(test_ind, test_xs)
    
    print("Converting to array form")
    if grid_model:
        for name, xs in [('train', train_xs), ('val', val_xs), ('test', test_xs)]:
            for i in range(num_arrays):
                '''
                lens = set()
                lens2 = set()
                
                for k in xs[i]:
                    lens.add(len(k))
                    for j in k:
                        lens2.add(j.shape)
                '''
                print(name, i, "stack")
                #print(len(xs[1]))
                
                xs[i] = np.stack(xs[i], axis=0)
                print(name, i, "reshape")
                xs[i] = xs[i].reshape((*xs[i].shape, 1)) #***3D***
        print("Train: length", len(train_xs))
        print("Lengths 0-10:", [len(x) for x in train_xs])
        print("Shapes 0-10:", [x.shape for x in train_xs])
        #input()
    else:
        train_xs = np.stack(train_xs, axis=0)
        train_speed_xs = np.stack(train_speed_xs, axis=0) if speed else []
        print([len(j) for j in train_speed_xs])
        val_xs = np.stack(val_xs, axis=0)
        val_speed_xs = np.stack(val_speed_xs, axis=0) if speed else []
        test_xs = np.stack(test_xs, axis=0)
        test_speed_xs = np.stack(test_speed_xs, axis=0) if speed else []
        print("Done train xs:", train_xs.shape)

    train_ys = np.vstack(train_ys)
    val_ys = np.vstack(val_ys)
    test_ys = np.vstack(test_ys)
    return train_xs, train_ys, val_xs, val_ys, test_xs, test_ys, train_speed_xs, val_speed_xs, test_speed_xs

def get_EIN_stats(tracks):
    '''
    for track in tracks:
        coords = []
        get_collisions(track.elements, coords=coords)
        # https://stackoverflow.com/questions/24467972/calculate-area-of-polygon-given-x-y-coordinates
        def PolyArea(x,y):
            return 0.5*np.abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
        xs, ys = [x for x, y, z in coords], [y for x, y, z in coords]
        area = PolyArea(xs, ys)
        track.enclosed_area = area
        assert track.enclosed_area >= 0
        
        min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
        l1, l2 = abs(max_x-min_x), abs(max_y-min_y)
        track.area = l1 * l2
        assert track.area >= 0
    '''
    #for track in tracks:
    #    track.num_elements = len(track.elements)
    
    print("Num tracks:", len(tracks))
    attrs = ['excitement', 'intensity', 'nausea', 'num_coords'] #, 'cost', 'num_elements']
    rows = []
    for attr in attrs:
        vals = [getattr(track, attr) for track in tracks]
        conf_int = st.norm.interval(alpha=0.95, loc=np.mean(vals), scale=st.sem(vals))
        conf_int = round(conf_int[1] - conf_int[0], 2)
        rows.append([round(sum(vals)/len(vals), 2), round(statistics.stdev(vals), 2), conf_int])
    return rows
    #print(tabulate(rows, headers=['attr', 'mean', 'st dev', '95% conf int.']))
    
    #vals = [track.enclosed_area for track in tracks]
    #print(f"Enclosed area\t{round(sum(vals)/len(vals), 2)}\t{round(statistics.stdev(vals), 2)}")
    #vals = [track.area for track in tracks]
    #print(f"Area\t{round(sum(vals)/len(vals), 2)}\t{round(statistics.stdev(vals), 2)}")

def get_avg_targets(tracks):
    value_funcs = {
        'airtime': lambda col_data: col_data._vars['total_air_time'],
        'max_speed': lambda col_data: col_data._vars['max_speed_mph'],
        'avg_speed': lambda col_data: sum(col_data._vars['speeds_mph']) / len(col_data._vars['speeds_mph']),
        'drops': lambda col_data: col_data._vars['drops'] & 0x3F,
        'intensity_ratio': lambda col_data: col_data._vars['intensity'],
    }
    
    results = {k: [] for k in value_funcs}
    for track in tracks:
        for target in value_funcs:
            results[target].append(value_funcs[target](track.final_col_data))
    for target, results_list in results.items():
        avg = sum(results_list) / len(results_list)
        stdev = statistics.stdev(results_list)
        conf_int = st.norm.interval(alpha=0.95, loc=np.mean(results_list), scale=st.sem(results_list))
        print(target, avg, stdev, conf_int)

def get_track_size_stats(tracks):
    import matplotlib.pyplot as plt
    sizes = np.zeros((150, 150), dtype=int)
    xs_, ys_, zs_ = [], [], []
    for track in tqdm(tracks):
        col_data = track.final_col_data
        xs = [pt['pt'].x for pt in col_data.points.values()]
        ys = [pt['pt'].y for pt in col_data.points.values()]
        zs = [pt['pt'].z for pt in col_data.points.values()]
        size_x, size_y, size_z = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
        sizes[:size_x, :size_y] += 1
        xs_.append(max(size_x, size_y))
        ys_.append(min(size_x, size_y))
        zs_.append(size_z)
    print("X:", sum(xs_)/len(xs_))
    print("Y:", sum(ys_)/len(ys_))
    print("Z:", sum(zs_)/len(zs_))
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    X, Y = np.meshgrid(np.linspace(0, 150, 150), np.linspace(0, 150, 150))
    ax.plot_surface(X, Y, Z=sizes, alpha=1)
    #plt.show()
    plt.savefig('track_size.png')

def get_track_subset_by_size(tracks, max_xy, max_z, max_coords):
    subset = []
    for track in tracks:
        col_data = track.final_col_data
        if len(col_data.points) > max_coords:
            continue
        
        xs = [pt['pt'].x for pt in col_data.points.values()]
        ys = [pt['pt'].y for pt in col_data.points.values()]
        size_xy = max(max(xs), max(ys)) - min(min(xs), min(ys))
        if size_xy > max_xy:
            continue
        
        zs = [pt['pt'].y for pt in col_data.points.values()]
        size_z = max(zs) - min(zs)
        if size_z > max_z:
            continue
        
        subset.append(track)
    
    return subset

if __name__ == '__main__':
    tracks, _ = load_tracks(track_dir="/Users/jcampbell/Projects/Research/tracknet/journal_wooden_rc_td9", min_track_pieces=50, max_track_pieces=500, load_all=True, check_collisions=True) #, save_filtered=True, check_collisions=True)
    get_avg_targets(tracks)
    input("Done")

    elmt_mapping = get_elmt_mapping()
    #tracks, _ = load_tracks(track_dir="/Users/jcampbell/Projects/Research/tracknet/journal_wooden_rc_td9_filtered", min_track_pieces=50, max_track_pieces=500, elmt_mapping=elmt_mapping, save_filtered=True) #, check_collisions=True) # , 
    #input()
    rows = defaultdict(list)
    import matplotlib.pyplot as plt
    for track_dir in glob("./shots_journal/*"):
        if 'packed_data' in track_dir or not os.path.isdir(track_dir) or 'mean-curves' in track_dir:
            continue

        tracks, _ = load_tracks(track_dir=track_dir, load_all=True)


        # display histogram
        #plt.hist(coords, bins=100) 
        #plt.savefig('num_coords_histogram.png')

        # get EIN stats
        e, i, n, c = get_EIN_stats(tracks)
        size = '_'.join(track_dir.split('/')[-1].split('_')[1:3])
        row = [track_dir.split('/')[-1].replace("_limitintensity", "").replace('_'+size, "")] + e + i + n + c

        rows[size].append(row)

    for size, size_rows in rows.items():
        size_rows.sort(key=lambda tup: tup[0])
        print("\n\n")
        print(size)
        print(tabulate(size_rows, headers=['model', 'E avg', 'E stdev', 'E 95% CI', 'I avg', 'I stdev', 'I 95% CI', 'N avg', 'N stdev', 'N 95% CI', 'C avg', 'C stdev', 'C 95% CI']))

    #input("done")
    
    '''
    tracks = dill.load(open("tracks_50_300_cols.dl", "rb"))
    tracks.sort(key=lambda track: track.excitement, reverse=True)
    print('\n'.join([f"{track.excitement}\t{track.name}" for track in tracks[:200]]))
    input()
    excitement_vs_durations = []
    for track in tqdm(tracks):
        col_data = track.final_col_data
        excitement_vs_durations.append((col_data._vars['SegmentTime'], track.excitement))
    
    import matplotlib.pyplot as plt
    plt.figure()
    #plt.xlim([0, 1])
    #plt.ylim([0, 1])
    plt.ylabel("Excitement")
    plt.xlabel("Duration")
    xs, ys = zip(*excitement_vs_durations)
    plt.scatter(xs, ys)
    plt.savefig(f'excitement_duration.png')
    '''
    
    '''
    #if not os.path.exists("tracks_50_300_cols.dl"):
    #    tracks, constraint_dict = load_tracks(min_track_len=50, max_track_len=300, check_collisions=True)
    #    dill.dump(tracks, open("tracks_50_300_cols.dl", "wb"))
    #else:
    #    tracks = dill.load(open("tracks_50_300_cols.dl", "rb"))
        
    max_z = []
    for track in tqdm(tracks):
        col_data = track.final_col_data
        xs = [pt['pt'].x for pt in col_data.points.values()]
        ys = [pt['pt'].y for pt in col_data.points.values()]
        zs = [pt['pt'].z for pt in col_data.points.values()]
        max_z.append(max(zs) - min(zs))
    max_z.sort()
    print("Zs Pct")
    print(len([x for x in max_z if x <= 10])/len(tracks), len([x for x in max_z if x <= 20])/len(tracks), len([x for x in max_z if x <= 30])/len(tracks))
    '''
    
    #pprint(brakes)
    
    #for track in tracks:
    #    print(SEGMENTS[track.elements[-1][0]], SEGMENTS[track.elements[-2][0]])
    
    #lengths = []
    #for track in tracks:
    #    lengths.append(len(track.final_col_data.points))
    #print("Average number of points in a track:", sum(lengths)/len(lengths))
    
    # get dimensions
    #get_track_size_stats(tracks)

    #for track in tracks:
    #    first_seg = track.elements[1]
    #    print(SEGMENTS[first_seg[0]])
    
    #elmt_mapping = get_elmt_mapping()
    
    #pprint(elmt_mapping)
    #print(list(sorted(list(elmt_mapping.values()))))
    
    #seqs = get_sequences(tracks)
    #dill.dump(seqs, open('seqs_any_start_size10.dl', 'wb'))
    
    #upward_tracks = get_upward_starting_tracks(tracks)
    #get_starting_sequences(upward_tracks, 24)
    
    '''
    for max_xy, max_z, max_coords in [(30, 20, 85), (30, 10, 80), (20, 20, 80), (math.inf, math.inf, math.inf)]:
        subset = get_track_subset_by_size(tracks, max_xy, max_z, max_coords)
        print(max_xy, max_z, max_coords, len(subset))
        
        track_dir = f'./shots/Dataset_n{max_coords}_l{max_xy}_h{max_z}/'
        if not os.path.exists(track_dir):
            os.makedirs(track_dir)
        for track in subset:
            save_track(track, track_dir=track_dir)
    '''
