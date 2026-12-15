## rctrl

import os
import pickle
import doctest
from collections import defaultdict

import numpy as np

from .misc import *
from .segments import *
from .speed import *
from .track_blocks import TRACK_BLOCKS, RCT_PREVIEW_TRACK_FLAG_0, TRACK_BLOCK_END
from .track_coords import *
from .track_definitions import *
from .track_descriptors import *
from .track_flags import *
from .vehicle_info import TrackVehicleInfoListDefault
from .wooden_rc_rtd import *
from .track_prices import TRACK_PRICES

# for each block piece:
# ---> entry conditions:   the STARTING angle and bank of the ENTIRE block. Starting diagonality of the block....
# ---> exit conditions *** only at the final block piece (TRACK_BLOCK_END): the exit angle, bank and diagonality of the block.
# Sequence of block pieces.

BLACKLIST2 = [
    #"ELEM_BRAKES", # temporarily
    
    # not supported by wooden RC
    "ELEM_FLAT_TO_60_DEG_UP_LONG_BASE",
    "ELEM_60_DEG_UP_TO_FLAT_LONG_BASE",
    "ELEM_60_DEG_DOWN_TO_FLAT_LONG_BASE",
    "ELEM_FLAT_TO_60_DEG_DOWN_LONG_BASE",
    "ELEM_INVERTED_90_DEG_UP_TO_FLAT_QUARTER_LOOP",
    "ELEM_RIGHT_QUARTER_TURN_1_TILE",
    "ELEM_LEFT_QUARTER_TURN_1_TILE",
    "RightQuarterTurn1TileDown90",
    "RightQuarterTurn1TileUp90",
    "LeftQuarterTurn1TileDown90",
    "LeftQuarterTurn1TileUp90",
    'ELEM_60_DEG_DOWN_TO_90_DEG_DOWN',
    'ELEM_60_DEG_DOWN_TO_FLAT',
    'ELEM_60_DEG_UP_TO_90_DEG_UP',
    'ELEM_60_DEG_UP_TO_FLAT',
    'ELEM_90_DEG_DOWN',
    'ELEM_90_DEG_DOWN_TO_60_DEG_DOWN',
    'ELEM_90_DEG_UP',
    'ELEM_90_DEG_UP_TO_60_DEG_UP',
    'ELEM_DIAG_60_DEG_DOWN_TO_FLAT',
    'ELEM_DIAG_60_DEG_UP_TO_FLAT',
    'ELEM_DIAG_FLAT_TO_60_DEG_DOWN',
    'ELEM_DIAG_FLAT_TO_60_DEG_UP',
    'ELEM_FLAT_TO_60_DEG_DOWN',
    'ELEM_FLAT_TO_60_DEG_UP',
    #'ELEM_END_STATION',
    #'ELEM_BEGIN_STATION',
    #'ELEM_MIDDLE_STATION',
    'ELEM_BRAKES',
    'ELEM_ON_RIDE_PHOTO',
    'ELEM_BLOCK_BRAKES'
]

class BlockPiece:
    def __init__(self, preview_track, seg_num, block_index, num_blocks):
        self.index = preview_track.index
        self.x, self.y, self.z = preview_track.x, preview_track.y, preview_track.z
        self.clearanceZ = preview_track.clearanceZ
        self.quarters = preview_track.quarters
        
        seg_name = SEGMENTS[seg_num]
        self.associated_segments = [(seg_num, seg_name)]
        
        #self.seg_nums = [seg_num]
        #self.seg_names = [SEGMENTS[seg_num]]
        self.block_index = block_index
                
        track_def = TRACK_DEFINITIONS[seg_num]
        self.vangle_start = track_def.vangle_start
        self.bank_start = track_def.bank_start
                
        coords = TRACK_COORDINATES[seg_num]
        self.temp_z = -coords.z_begin//8 + coords.z_end//8
        #self.z_begin, self.z_end = coords.z_begin, coords.z_end
        self.starts_diagonal = False
        if seg_name in TRACK_DESCRIPTORS:
            self.starts_diagonal = TRACK_DESCRIPTORS[seg_name].starts_diagonal
        
        self.ending_piece = block_index == num_blocks-1
        self.starting_piece = block_index == 0
        if self.ending_piece:
            self.vangle_end = track_def.vangle_end
            self.bank_end = track_def.bank_end    
            self.ends_diagonal = bool(coords.rotation_end & 4) # (v.direction & (1<<2)) != 0
            self.rotation_end = coords.rotation_end
            self.coords_y = coords.y
        else:
            self.vangle_end = None
            self.bank_end = None
            self.ends_diagonal = None
            self.rotation_end = None
            self.coords_y = None
    
    def to_tuple(self):
        return (self.x, self.y, self.z, self.clearanceZ, self.quarters.tileQuarter, self.quarters.zQuarter, self.vangle_start, self.bank_start, self.vangle_end, self.bank_end, self.ends_diagonal, self.temp_z, self.starts_diagonal, self.block_index, self.rotation_end, self.coords_y)
    
    def __str__(self):
        s = f'{self.block_index}'
        if self.ending_piece:
            s += ' (end)'
        for seg_num, seg_name in self.associated_segments:
            s += f' {seg_name}({seg_num}),'
        return s
    
    def __repr__(self):
        return self.__str__()
    
    ### TODO: x, y, z
    def compatible_with_next_piece(self, other):
        # if this is an ending piece, then check that the end is compatible with start of the next.
        if self.ending_piece:
            angle_bank_match = self.vangle_end == other.vangle_start and self.bank_end == other.bank_start and self.ends_diagonal == other.starts_diagonal and other.block_index == 0
            if not angle_bank_match:
                return False
            
            #if "VERTICAL_LOOP" in self.associated_segments[0][1]:
            #    if self.bank_end != TRACK_BANK_NONE or other.bank_start != TRACK_BANK_NONE:
            #        return False
            #    print(self.vangle_end)
            #    #assert self.vangle_end == TRACK_SLOPE_UP_25
            
            return True
        
        # this is a starting or middle piece of a block. check that the starting angle, bank and diagonality of the block is compatible.
        starting_angles_and_banks = self.vangle_start == other.vangle_start and self.bank_start == other.bank_start and self.starts_diagonal == other.starts_diagonal and self.temp_z == other.temp_z # and self.x == other.x and self.y == other.y and self.z == other.z
        if not starting_angles_and_banks:
            return False
        
        return self.block_index+1 == other.block_index
    
    def associate_with_segment(self, seg_num, block_index, num_blocks):
        track_def = TRACK_DEFINITIONS[seg_num]
        assert self.vangle_start == track_def.vangle_start
        assert self.bank_start == track_def.bank_start
        
        coords = TRACK_COORDINATES[seg_num]
        assert self.temp_z == -coords.z_begin//8 + coords.z_end//8
        #assert self.z_begin == coords.z_begin, f"{SEGMENTS[seg_num]}, {self.z_begin}, {coords.z_begin}, {[SEGMENTS[s] for s, x in self.associated_segments]}, {self}"
        #assert self.z_end == coords.z_end
        
        seg_name = SEGMENTS[seg_num]
        if seg_name in TRACK_DESCRIPTORS:
            assert self.starts_diagonal == TRACK_DESCRIPTORS[SEGMENTS[seg_num]].starts_diagonal
        
        ending_piece = block_index == num_blocks-1
        assert ending_piece == self.ending_piece
        starting_piece = block_index == 0
        assert starting_piece == self.starting_piece
        
        self.associated_segments.append((seg_num, SEGMENTS[seg_num]))

if not os.path.exists('rct2_cache.pkl'):
    BLOCK_PIECES = {}
    BLOCK_PIECE_SEQUENCE_TO_SEGMENT = {}
    SEGMENT_TO_BLOCK_PIECE_SEQUENCE = {}
    TRACK_BLOCK_TO_BLOCK_PIECES = defaultdict(list)
    for seg_num, block in enumerate(TRACK_BLOCKS):
        seg_name = SEGMENTS[seg_num]
        if seg_name in BLACKLIST2:
            continue
        if "COVERED" in seg_name:
            continue
        
        track_def = TRACK_DEFINITIONS[seg_num]
        if track_def.type not in WOODEN_ROLLER_COASTER_RTD["EnabledTrackPieces"]:
            continue
        
        tups = []
        for block_index, piece in enumerate(block):
            block_piece = BlockPiece(piece, seg_num, block_index, len(block))
            TRACK_BLOCK_TO_BLOCK_PIECES[seg_num].append(block_piece)
            tup = block_piece.to_tuple()
            if tup not in BLOCK_PIECES:
                BLOCK_PIECES[tup] = block_piece
            else:
                BLOCK_PIECES[tup].associate_with_segment(seg_num, block_index, len(block))
            tups.append(tup)
        tups = tuple(tups)
        if "STATION" not in seg_name:
            BLOCK_PIECE_SEQUENCE_TO_SEGMENT[tups] = (seg_num, seg_name)
        SEGMENT_TO_BLOCK_PIECE_SEQUENCE[seg_num] = tups

    #for tup, block_piece in BLOCK_PIECES.items():
    #    print(block_piece)

    BLOCK_PIECE_TO_INDEX = {k: i for i, k in enumerate(BLOCK_PIECES)}
    INDEX_TO_BLOCK_PIECE = {i: k for i, k in enumerate(BLOCK_PIECES)}

    BLOCK_PIECE_CONSTRAINTS = defaultdict(set)
    for tup, block_piece in BLOCK_PIECES.items():
        #BLOCK_PIECE_CONSTRAINTS[tup] = []
        for tup2, block_piece2 in BLOCK_PIECES.items():
            if tup == tup2:
                continue
            
            if block_piece.compatible_with_next_piece(block_piece2):
                BLOCK_PIECE_CONSTRAINTS[tup].add(block_piece2)

    for tup, block_piece in BLOCK_PIECES.items():
        if not block_piece.starting_piece:
            continue
        
        block_piece.compatible_ending_pieces = []
        for seg_num, seg_name in block_piece.associated_segments:
            pieces_for_segment = TRACK_BLOCK_TO_BLOCK_PIECES[seg_num]
            last_piece = pieces_for_segment[-1]
            assert last_piece.ending_piece
            block_piece.compatible_ending_pieces.append(last_piece)

    NEXT_PIECES_FOR_SEQUENCE = defaultdict(set)
    for piece_tups, (seg_num, seg_name) in BLOCK_PIECE_SEQUENCE_TO_SEGMENT.items():
        for i in range(1, len(piece_tups)):
            piece_tup_partial = piece_tups[:i]
            next_tup = piece_tups[i]
            
            block_piece, block_piece2 = BLOCK_PIECES[piece_tup_partial[-1]], BLOCK_PIECES[next_tup]
            if block_piece.compatible_with_next_piece(block_piece2):
                NEXT_PIECES_FOR_SEQUENCE[piece_tup_partial].add(block_piece2)

    SEGMENTS_BY_STARTING_PIECES = {}
    for piece_tups in BLOCK_PIECE_SEQUENCE_TO_SEGMENT:
        for i in range(1, len(piece_tups)):
            starting_block_pieces = piece_tups[:i]
            seg_nums = []
            sz = len(starting_block_pieces)
            for piece_tups2, (seg_num, seg_name) in BLOCK_PIECE_SEQUENCE_TO_SEGMENT.items():
                if piece_tups2[:sz] == starting_block_pieces:
                    seg_nums.append(seg_num)
            SEGMENTS_BY_STARTING_PIECES[tuple(starting_block_pieces)] = seg_nums
            #return seg_nums

    '''
    def get_segments_by_starting_pieces(starting_block_pieces):
        >>> tup = list(BLOCK_PIECE_SEQUENCE_TO_SEGMENT)[0]
        >>> num, _ = BLOCK_PIECE_SEQUENCE_TO_SEGMENT[tup]
        >>> tup = tup[:-1]
        >>> nums = get_segments_by_starting_pieces(tup)
        >>> nums
        [0, 16, 17, 18, 19, 38, 39, 117, 133, 134]
        >>> num in nums
        True
        seg_nums = []
        sz = len(starting_block_pieces)
        for piece_tups, (seg_num, seg_name) in BLOCK_PIECE_SEQUENCE_TO_SEGMENT.items():
            if piece_tups[:sz] == starting_block_pieces:
                seg_nums.append(seg_num)
        return seg_nums

    for tup, next_pieces in BLOCK_PIECE_CONSTRAINTS.items():
        piece = BLOCK_PIECES[tup]
        print(piece, "-->")
        if piece.ending_piece and len(piece.associated_segments) > 1: # any("QUARTER_TURN_3_TILES" in name for num, name in piece.associated_segments):
            
            
            for seg_num, seg_name in piece.associated_segments:
                print(seg_name, TRACK_COORDINATES[seg_num])
        for piece in next_pieces:
            print(piece)
        print("\n\n")
        assert len(next_pieces) > 0, str(tup)
    '''
    pickle.dump([BLOCK_PIECES, BLOCK_PIECE_SEQUENCE_TO_SEGMENT, SEGMENT_TO_BLOCK_PIECE_SEQUENCE, TRACK_BLOCK_TO_BLOCK_PIECES, BLOCK_PIECE_TO_INDEX, INDEX_TO_BLOCK_PIECE, BLOCK_PIECE_CONSTRAINTS, NEXT_PIECES_FOR_SEQUENCE, SEGMENTS_BY_STARTING_PIECES], open("rct2_cache.pkl", 'wb'))
else:
    BLOCK_PIECES, BLOCK_PIECE_SEQUENCE_TO_SEGMENT, SEGMENT_TO_BLOCK_PIECE_SEQUENCE, TRACK_BLOCK_TO_BLOCK_PIECES, BLOCK_PIECE_TO_INDEX, INDEX_TO_BLOCK_PIECE, BLOCK_PIECE_CONSTRAINTS, NEXT_PIECES_FOR_SEQUENCE, SEGMENTS_BY_STARTING_PIECES = pickle.load(open('rct2_cache.pkl', 'rb'))

def get_pieces_for_track(track):
    indices = []
    for seg_num, seg_flags in track.elements:
        seg_name = SEGMENTS[seg_num]
        if "STATION" in seg_name:
            continue
        for piece in TRACK_BLOCK_TO_BLOCK_PIECES[seg_num]:
            indices.append(BLOCK_PIECE_TO_INDEX[piece.to_tuple()])
    return indices

_X_SET = [0, -32, 32, -64, -96, -128, 255]
_Y_SET = [0, -32, 32, -64, 64, -96, 96, -128, -160, 128, 160, 255]
_Z_SET = [0, 8, 16, 24, 32, 48, 120, 255]
_CZ_SET = [0, 4, 8, 16, 32, 64, 96, 255]
_TEMPZ_SET = [-8, -4, -3, -2, -1, 0, 1, 2, 3, 4, 8]
_COORDSY_SET = [-160, -96, -64, -32, 0, 32, 64, 96, 160]
_VANGLE_SET = [0, 2, 4, 6, 8]
_BANK_SET   = [0, 2, 4]
_ROT_END_SET = [0, 1, 2, 3, 4, 7]
_BLOCK_INDEX_SET = list(range(15))

def _one_hot(val, values):
    out = np.zeros((len(values),), np.float32)
    out[values.index(val)] = 1.0
    return out

def _norm_from_set(val, values):
    i = values.index(val)
    if len(values) == 1:
        return np.float32(0.0)
    return np.float32(-1.0 + 2.0 * (i / (len(values) - 1)))

def _bitmask8_to_bits(v):
    v = int(v)
    return np.asarray([(1.0 if ((v >> b) & 1) else 0.0) for b in range(8)], np.float32)

def featurize_block_piece(bp) -> np.ndarray:
    f = []
    f += [_norm_from_set(bp.x, _X_SET)]
    f += [_norm_from_set(bp.y, _Y_SET)]
    f += [_norm_from_set(bp.z, _Z_SET)]
    f += [_norm_from_set(bp.clearanceZ, _CZ_SET)]
    f += [_norm_from_set(bp.temp_z, _TEMPZ_SET)]

    tb = _bitmask8_to_bits(bp.quarters.tileQuarter)
    zb = _bitmask8_to_bits(bp.quarters.zQuarter)
    f += list(tb); f += [np.float32(tb.mean())]
    f += list(zb); f += [np.float32(zb.mean())]

    f += list(_one_hot(bp.vangle_start, _VANGLE_SET))
    f += list(_one_hot(bp.bank_start, _BANK_SET))
    f += [np.float32(1.0 if bp.starts_diagonal else 0.0)]
    f += [np.float32(1.0 if bp.starting_piece else 0.0)]
    f += [np.float32(1.0 if bp.ending_piece else 0.0)]

    if bp.vangle_end is None:
        f += [1.0] + [0.0] * len(_VANGLE_SET)
    else:
        f += [0.0] + list(_one_hot(bp.vangle_end, _VANGLE_SET))

    if bp.bank_end is None:
        f += [1.0] + [0.0] * len(_BANK_SET)
    else:
        f += [0.0] + list(_one_hot(bp.bank_end, _BANK_SET))

    f += [
        np.float32(1.0 if bp.ends_diagonal is None else 0.0),
        np.float32(1.0 if bp.ends_diagonal is True else 0.0),
        np.float32(1.0 if bp.ends_diagonal is False else 0.0),
    ]

    if bp.rotation_end is None:
        f += [1.0] + [0.0] * len(_ROT_END_SET)
    else:
        f += [0.0] + list(_one_hot(bp.rotation_end, _ROT_END_SET))

    if bp.coords_y is None:
        f += [1.0, 0.0]
    else:
        f += [0.0, _norm_from_set(bp.coords_y, _COORDSY_SET)]

    f += list(_one_hot(bp.block_index, _BLOCK_INDEX_SET))
    return np.asarray(f, np.float32)

if __name__ == "__main__":
    doctest.testmod()