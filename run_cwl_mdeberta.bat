@echo off
setlocal
set PYTHONUTF8=1

python train_intent_sampling.py --data unified --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --loss cwl --seed 42
python train_intent_sampling.py --data unified --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --loss cwl --seed 43
python train_intent_sampling.py --data unified --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --loss cwl --seed 44
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --loss cwl --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --loss cwl --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --loss cwl --seed 44

echo.
echo ====== CWL mDeBERTa DONE - check results\summary_sampling.csv ======
endlocal
