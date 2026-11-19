"""RoboCasa relationship benchmark."""

from robocasa_relations.environment_guard import check_environment

check_environment()

# Importing the class registers the ConfiguredKitchen environment with robosuite.
from robocasa_relations.environments.kitchen.configured_kitchen import (  # noqa: E402, F401
    ConfiguredKitchen,
)
