@echo off
setlocal

python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling none --loss cwl --seed 43
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling none --loss cwl --seed 44
python train_intent_sampling.py --data unified --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --loss cwl --seed 42
python train_intent_sampling.py --data unified --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --loss cwl --seed 43
python train_intent_sampling.py --data unified --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --loss cwl --seed 44
python train_intent_sampling.py --data unified --model bert-base-multilingual-cased --batch 16 --accum 2 --sampling none --loss cwl --seed 42
python train_intent_sampling.py --data unified --model bert-base-multilingual-cased --batch 16 --accum 2 --sampling none --loss cwl --seed 43
python train_intent_sampling.py --data unified --model bert-base-multilingual-cased --batch 16 --accum 2 --sampling none --loss cwl --seed 44

python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling none --loss cwl --seed 42
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling none --loss cwl --seed 43
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling none --loss cwl --seed 44
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --loss cwl --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --loss cwl --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --loss cwl --seed 44
python train_intent_sampling.py --data unified_kc --model bert-base-multilingual-cased --batch 16 --accum 2 --sampling none --loss cwl --seed 42
python train_intent_sampling.py --data unified_kc --model bert-base-multilingual-cased --batch 16 --accum 2 --sampling none --loss cwl --seed 43
python train_intent_sampling.py --data unified_kc --model bert-base-multilingual-cased --batch 16 --accum 2 --sampling none --loss cwl --seed 44

echo.
echo ====== CWL BASELINE DONE - check results\summary_sampling.csv ======
endlocal
