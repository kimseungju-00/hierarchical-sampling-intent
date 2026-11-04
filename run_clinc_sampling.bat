@echo off
setlocal

python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling none --seed 42
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 42
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 42
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 42
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling none --seed 43
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 43
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 43
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 43
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling none --seed 44
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 44
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 44
python train_intent_sampling.py --data unified_kc --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 44

python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling none --seed 44
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 44
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 44
python train_intent_sampling.py --data unified_kc --model microsoft/infoxlm-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 44

python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 42
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 43
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling none --seed 44
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling lang --alpha 1.0 --seed 44
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling hier --alpha 0.5 --seed 44
python train_intent_sampling.py --data unified_kc --model microsoft/mdeberta-v3-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 44

echo.
echo ====== CLINC SAMPLING DONE - check results\summary_sampling.csv ======
endlocal
