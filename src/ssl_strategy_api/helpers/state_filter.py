from ssl_strategy_api.models import WorldState


class WorldStateFilter:
    """Smooths noisy vision data. Version 0 passes the state through unchanged."""

    def reset(self) -> None:
        # nothing to clear yet, the real filter will drop its history here
        pass

    def update(self, raw_world_state: WorldState) -> WorldState:
        # version 0: return the raw state so every role can already call this
        return raw_world_state

# in each role: __init__ creates self.world_state_filter = WorldStateFilter()
# reset() calls self.world_state_filter.reset()
# first line of decide(): state = self.world_state_filter.update(state)