dirdate=$(date +%Y-%m-%d-%H-%M-%S)

# EvoREP on NATS-Bench and NDS
seed=1
ptype='nasbench201' #'nasbenchsss', 'nds_darts', 'nds_amoeba', 'nds_enas', 'nds_pnas', 'nds_nasnet'
dataset=cifar10 #cifar10, cifar100, ImageNet16-120, NDS only supports cifar10
num_train_samples=1000 #500 for NDS, 1000 for NATS-Bench
nohup python evolve_proxy.py --ptype $ptype --GPU '0' --seed $seed --dataset $dataset --batch_size 128 --num_train_samples 1000 --pop_size 50 --num_generations 100 >> ./$seed-EvoREP_search_$ptype-$dataset-$dirdate.log 2>&1 &
