from trl import SFTConfig, SFTTrainer
import inspect
try:
    print("SFTConfig fields:", list(SFTConfig.__dataclass_fields__.keys()))
except Exception as e:
    print("SFTConfig error:", e)

try:
    print("SFTTrainer init sig:", inspect.signature(SFTTrainer.__init__))
except Exception as e:
    print("SFTTrainer error:", e)
