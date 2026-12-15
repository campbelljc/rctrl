# rctrl

"""Keep zero ride-table suffixes out of rollout storage and learner batching."""
import numpy as np

from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.utils.spaces.space_utils import batch as batch_items, unbatch


def ride_table_rows(table):
    assert table.ndim == 2
    if len(table) and np.any(table[-1] != 0):
        return len(table)
    occupied = np.flatnonzero(np.any(table != 0, axis=1))
    return int(occupied[-1]) + 1 if len(occupied) else 0


class PackRideObservations(ConnectorV2):
    """Store individual compact observations; pad only the current inference batch."""
    def __call__(self, *, rl_module, batch, episodes, **kwargs):
        assert Columns.OBS not in batch
        observations = []
        for episode in self.single_agent_episode_iterator(episodes, agents_that_stepped_only=True):
            assert not episode.is_numpy, 'Ride-table packing requires episodes_to_numpy=False'
            observation = episode.get_observations(-1)
            table = observation['ride_table']
            count = ride_table_rows(table)
            if count < table.shape[0]:
                # Own the prefix: a view would keep the full padded allocation alive.
                # Mutate this dict so the episode's last-observation cache agrees.
                observation['ride_table'] = table[:count].copy()
                episode.set_observations(new_data=observation, at_indices=-1)
            observations.append((episode, observation))

        count = max((observation['ride_table'].shape[0] for _, observation in observations), default=0)
        for episode, observation in observations:
            table = observation['ride_table']
            if table.shape[0] < count:
                padded = np.zeros((count, table.shape[1]), dtype=table.dtype)
                padded[:table.shape[0]] = table
                observation = dict(observation, ride_table=padded)
            self.add_batch_item(batch, Columns.OBS, observation, episode)
        return batch


def make_ride_observation_connector(env=None, spaces=None, device=None):
    return PackRideObservations()


class BatchRideObservations(ConnectorV2):
    """Allocate the compact learner table once, before default column batching."""
    def __call__(self, *, rl_module, batch, episodes, shared_data, **kwargs):
        if Columns.OBS not in batch:
            return batch
        column = batch[Columns.OBS]
        assert isinstance(column, dict), 'Expected single-agent observations grouped by episode'
        observations = []
        episode_ids = []
        for (episode_id,), items in column.items():
            for item in items:
                # Older dense/numpy episodes arrive as one batched item per chunk.
                if item['ride_table'].ndim == 3:
                    items_to_add = unbatch(item)
                else:
                    items_to_add = [item]
                observations.extend(items_to_add)
                episode_ids.extend([episode_id] * len(items_to_add))
        assert observations

        tables = [observation['ride_table'] for observation in observations]
        counts = [ride_table_rows(table) for table in tables]
        feature_count = tables[0].shape[1]
        dtype = tables[0].dtype
        assert all(table.shape[1] == feature_count and table.dtype == dtype for table in tables)
        packed = np.zeros((len(tables), max(counts), feature_count), dtype=dtype)
        for index, (table, count) in enumerate(zip(tables, counts)):
            packed[index, :count] = table[:count]
        observations = batch_items([
            {key: value for key, value in observation.items() if key != 'ride_table'}
            for observation in observations
        ], individual_items_already_have_batch_dim=False)
        observations['ride_table'] = packed
        batch.setdefault(DEFAULT_MODULE_ID, {})[Columns.OBS] = observations
        del batch[Columns.OBS]
        shared_data['memorized_map_structure'] = episode_ids
        return batch
