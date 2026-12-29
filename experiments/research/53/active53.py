"""Re-run the same loop with each learner in charge, on new seeds."""

from run53 import OUTPUTS, main

if __name__ == "__main__":
    main(tuple(range(5325, 5349)), OUTPUTS[:-1])
