@echo off
setlocal
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.1 --seed 42
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.3 --seed 42
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 42
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 42
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling none --seed 42
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 42
echo.
echo ====== ALPHA SWEEP DONE - check results\summary_sampling.csv ======
endlocal
