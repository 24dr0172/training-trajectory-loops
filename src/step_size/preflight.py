"""One epoch on the excluded seed 919101. Its output is never analysed."""
import sys
from train import inputs,train,ROOT
train('plain10',919101,inputs(),ROOT/'preflight'/sys.argv[1],trial=True)
