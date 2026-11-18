"""Score the four registered policy forecasts with the batch 1 scorer."""

from experiments import score_exp11

if __name__ == "__main__":
    score_exp11.BATCH = "batch2"
    score_exp11.main()
