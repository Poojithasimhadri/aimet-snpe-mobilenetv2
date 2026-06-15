# Import AdaroundParameters class from AIMET
# This class stores all configuration parameters required by Adaround
from aimet_torch.adaround.adaround_weight import AdaroundParameters

# Import Python's inspect module
# Used to examine functions, classes, and their arguments
import inspect

# Print heading
print("AdaroundParameters Signature:")

# Display constructor arguments of AdaroundParameters
# Helps us understand what inputs Adaround expects
print(inspect.signature(AdaroundParameters))
