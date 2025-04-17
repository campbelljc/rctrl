NUM_ROLLOUT_WORKERS = 0 #8
#if NUM_ROLLOUT_WORKERS < 8:
#    input("Warning: Rollout workers less than 8.")

env_config = {
    'map_size': (57, 57), # (87, 87), #(18, 18), #(33, 33), # (12, 12), # (12, 12),
    "action_type": 'wide', # 'turtle',
    "actions": ['add'], #['replace', 'add'], #['replace'],
    "action_space_type": 'normal', # 'extended',
    "random_invalid_rides": True,
    #"headless": True,
    
    'park_filename': '1-Barony Bridge (with path).park',
    "use_park_dataset": False, # True,
    #"load_model": "checkpoint",
    
    "render": False,
    "verbose": False,
}
