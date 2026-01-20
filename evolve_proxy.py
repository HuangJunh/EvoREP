import argparse
import datetime
import pandas as pd
import datasets
import random
import numpy as np
import torch
import os, copy, time, logging, sys, pickle, inspect
from scipy import stats
from searchspace import searchspace
from score_function.score import score_nds
from utils import initialize_population, evolve, save_population, fitness_evaluation, pbest_solution_pool_updating, gbest_solution_pool_updating, select_best_solutions
import plot

parser = argparse.ArgumentParser(description='EvoREP')
parser.add_argument('--data_loc', default='./data', type=str, help='dataset folder')
parser.add_argument('--api_loc', type=str, default='./APIs', help='path to API')
parser.add_argument('--save_loc', default='./results', type=str, help='folder to save results')
parser.add_argument('--save_string', default='EvoREP', type=str, help='prefix of results file')
parser.add_argument('--ptype', default='nds_darts', type=str, help='the nas search space to use, nds_pnas nds_enas  nds_darts nds_darts_fix-w-d nds_nasnet nds_amoeba nds_resnet nds_resnext-a nds_resnext-b')
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--repeat', default=1, type=int, help='how often to repeat a single image with a batch')
parser.add_argument('--augtype', default='none', type=str, help='which perturbations to use')
parser.add_argument('--GPU', default='0', type=str)
parser.add_argument('--seed', default=1, type=int)
parser.add_argument('--seed_benchmark', default=1, type=int)
parser.add_argument('--init', default='', type=str)
parser.add_argument('--trainval', default=False, action='store_true')
parser.add_argument('--dropout', action='store_true')
parser.add_argument('--dataset', default='cifar10', type=str)
parser.add_argument('--acc_type', default='ori-test', type=str)
parser.add_argument('--n_samples', default=1000, type=int)
parser.add_argument('--n_runs', default=100, type=int)
parser.add_argument('--num_train_samples', default=1000, type=int)
parser.add_argument('--num_generations', default=50, type=int)
parser.add_argument('--pop_size', default=50, type=int)
parser.add_argument('--particle_length', default=9, type=int)
parser.add_argument('--save_dir', default='./results', type=str, help='folder to save results')
parser.add_argument('--vel_max', default=4, type=float, help='maximum velocity')
parser.add_argument('--fitness_gamma', default=1e-4, type=float, help='weight factor in calculating the fitness, {1e-4}')
parser.add_argument('--sparsification_trigger_threshold', default=1, type=float, help='threshold to trigger sparsification')
parser.add_argument('--cmin', default=1.0, type=float, help='minimum value of c1,c2')
parser.add_argument('--cmax', default=3.0, type=float, help='maximum value of c1,c2')
args = parser.parse_args()

def aggregate_scores(individual, scores):
    comprehensive_scores = np.sum(individual * np.log(scores).T, axis=1)
    return comprehensive_scores

def score_calculation(inputs, targets, indices):
    search_space = searchspace.get_search_space(args)
    scores_NASWOT = np.zeros(len(indices))
    scores_MeCo = np.zeros(len(indices))
    scores_Params = np.zeros(len(indices))
    scores_SNIP = np.zeros(len(indices))
    scores_NTK = np.zeros(len(indices))
    scores_SZiCo = np.zeros(len(indices))
    scores_Sweetimator = np.zeros(len(indices))
    scores_AZE = np.zeros(len(indices))
    scores_AZP = np.zeros(len(indices))
    val_accs = np.zeros(len(indices))
    print('args.trainval: ', args.trainval)
    for i,ind in enumerate(indices):
        try:
            network = search_space.get_net(ind)
        except:
            try:
                network = search_space.get_network(ind)
            except Exception as e:
                print(e)
        try:
            NASWOT, MeCo, Params, SNIP, NTK, SZiCo, Sweetimator, AZE, AZP = score_nds(network, device, inputs, targets, args)
            scores_NASWOT[i] = NASWOT
            scores_MeCo[i] = MeCo
            scores_Params[i] = Params
            scores_SNIP[i] = SNIP
            scores_SZiCo[i] = SZiCo
            scores_NTK[i] = NTK
            scores_Sweetimator[i] = Sweetimator
            scores_AZE[i] = AZE
            scores_AZP[i] = AZP

            val_accs[i] = search_space.get_final_accuracy(ind, args.acc_type, args.trainval) #get validation acc, 200 epochs
        except Exception as e:
            print(e)
        finally:
            torch.cuda.empty_cache()
    return scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, val_accs

def score_calc_full(inputs, targets, args):
    sspace = searchspace.get_search_space(args)
    scores_NASWOT = np.zeros(len(sspace))
    scores_MeCo = np.zeros(len(sspace))
    scores_Params = np.zeros(len(sspace))
    scores_SNIP = np.zeros(len(sspace))
    scores_NTK = np.zeros(len(sspace))
    scores_SZiCo = np.zeros(len(sspace))
    scores_AZE = np.zeros(len(sspace))
    scores_AZP = np.zeros(len(sspace))
    scores_Sweetimator = np.zeros(len(sspace))
    test_accs = np.zeros(len(sspace))
    print('args.trainval: ', args.trainval)
    for i, (uid, network) in enumerate(sspace):
        try:
            NASWOT, MeCo, Params, SNIP, NTK, SZiCo, Sweetimator, AZE, AZP = score_nds(network, device, inputs, targets, args)
            scores_NASWOT[i] = NASWOT
            scores_MeCo[i] = MeCo
            scores_Params[i] = Params
            scores_SNIP[i] = SNIP
            scores_SZiCo[i] = SZiCo
            scores_NTK[i] = NTK
            scores_Sweetimator[i] = Sweetimator
            scores_AZE[i] = AZE
            scores_AZP[i] = AZP
            test_accs[i] = sspace.get_final_accuracy(uid, args.acc_type, args.trainval)
        except Exception as e:
            print(e)
    return scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, test_accs


def performance_evaluation(population, scores_proxies):
    scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, val_accs = scores_proxies
    SCORES = [scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP]
    KTau_list = []
    Num_proxy_list = []
    for particle in population:
        num_active_proxy = sum(1 for p in particle if p != 0)
        Num_proxy_list.append(num_active_proxy)

        scores = aggregate_scores(particle, SCORES)
        tau, p = stats.kendalltau(val_accs, scores)
        KTau_list.append(tau)
    return KTau_list, Num_proxy_list

def obtain_test_performance(indi, SCORES, test_accs):
    scores = aggregate_scores(indi, SCORES)
    final_ktau, p = stats.kendalltau(test_accs, scores)
    final_rho, pp = stats.spearmanr(test_accs, scores)
    return final_ktau, final_rho

def configuration_setup(task_, istrain):
    # setting the args parameters
    if task_.__contains__('nasbench'):
        ptype, dset = task_.split('_')
        args.ptype = ptype
        args.dataset = dset
        if args.dataset == 'cifar10':
            args.data_loc = './data/CIFAR10_data/'
            if istrain:
                args.acc_type = 'x-valid'
            else:
                args.acc_type = 'ori-test'
        elif args.dataset == 'cifar100':
            args.data_loc = './data/CIFAR100_data/'
            if istrain:
                args.acc_type = 'x-valid'
            else:
                args.acc_type = 'x-test'
        else:
            args.data_loc = './data/ImageNet16/'
            if istrain:
                args.acc_type = 'x-valid'
            else:
                args.acc_type = 'x-test'
    else:
        args.ptype = task_
        args.dataset = 'cifar10'
        args.data_loc = './data/CIFAR10_data/'
        if istrain:
            args.acc_type = 'x-valid'
        else:
            args.acc_type = 'x-test'

def performance_test(archive_set):
    args.trainval = False
    final_KTau_set, final_rho_set, Num_proxy_set = [], [], []
    record_KTau_set, record_rho_set, record_Num_proxy_set = [], [], []
    logging.info('Target task: [%s_%s]', args.ptype, args.dataset)
    for indi in archive_set:
        num_active_proxies = sum(1 for p in indi if p != 0)
        Num_proxy_set.append(num_active_proxies)
        logging.info('[NASWOT:%s, MeCo:%s, Params:%s, SNIP:%s, NTK:%s, SZiCo:%s, Sweetimator:%s, AZE:%s, AZP:%s, Num_active_proxies: %d]' % (indi[0], indi[1], indi[2], indi[3], indi[4], indi[5], indi[6], indi[7], indi[8], num_active_proxies))
        logging.info('\n(1)%s\n(2)%s\n(3)%s\n(4)%s\n(5)%s\n(6)%s\n(7)%s\n(8)%s\n(9)%s\n Num_active_proxies: %d]' % (
            indi[0], indi[1], indi[2], indi[3], indi[4], indi[5], indi[6], indi[7], indi[8], num_active_proxies))

        final_ktaus, final_rhos = [], []
        if init_ptype.__contains__('nasbench'):
            task = init_ptype + '_' + init_dataset
            configuration_setup(task, False)
            if os.path.isfile('./performance_sets/performance_set_%d_%d.pkl' % (args.batch_size, args.seed_benchmark)):
                with open('./performance_sets/performance_set_%d_%d.pkl' % (args.batch_size, args.seed_benchmark), 'rb') as f:
                    performance_set = pickle.load(f)
                [scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, val_accs, test_accs] = performance_set[task]
            else:
                print('no performance set file for batchsize %d and seed %d' % (args.batch_size, args.seed_benchmark))
                train_loader = datasets.get_data(args.dataset, args.data_loc, args.trainval, args.batch_size, args.augtype, args.repeat, args)
                data_iterator = iter(train_loader)
                inputs_, targets_ = next(data_iterator)
                # for nasbench, evaluated on val acc, test on all architectures
                scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, test_accs = score_calc_full(inputs_, targets_, args)

        else:
            task = init_ptype
            configuration_setup(task, False)
            if os.path.isfile('./performance_sets/performance_set_%d_%d.pkl'%(args.batch_size, args.seed_benchmark)) and task != init_ptype:
                with open('./performance_sets/performance_set_%d_%d.pkl'%(args.batch_size, args.seed_benchmark), 'rb') as f:
                    performance_set = pickle.load(f)
                [scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, val_accs, test_accs] = performance_set[task]
            else:
                print('no performance set file for batchsize %d and seed %d' % (args.batch_size, args.seed_benchmark))
                train_loader = datasets.get_data(args.dataset, args.data_loc, args.trainval, args.batch_size, args.augtype, args.repeat, args)
                data_iterator = iter(train_loader)
                inputs_, targets_ = next(data_iterator)
                # for nds, eval on test acc of train indices,test on test acc of test indices (rest of the architectures)
                scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, test_accs = score_calculation(inputs_, targets_, test_indices)

        SCORES = [scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP]
        ktau_task, rho_task = obtain_test_performance(indi, SCORES, test_accs)

        task_name = '***** ***** Target Task ' + task + '***** *****'
        logging.info("on [%s], Test KTau: %.4f, Test Rho: %.4f",task_name, ktau_task, rho_task)
        record_KTau_set.append(ktau_task)
        record_rho_set.append(rho_task)
        record_Num_proxy_set.append(num_active_proxies)

        final_ktaus.append(ktau_task)
        final_rhos.append(rho_task)
        print()
        final_KTau_set.append(final_ktaus)
        final_rho_set.append(final_rhos)
    return final_KTau_set, final_rho_set, Num_proxy_set, [record_KTau_set, record_rho_set, record_Num_proxy_set]

def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    # torch.cuda.synchronize()
    args.trainval = True
    args.curr_gen = 0
    gen_no = 0
    start = time.time()

    # goes back to target task setup
    if init_ptype.__contains__('nasbench'):
        configuration_setup(init_ptype+'_'+init_dataset, istrain=True)
    else:
        configuration_setup(init_ptype, istrain=True)

    print(args)

    population = initialize_population(args)
    KTau_list, Num_proxy_list = performance_evaluation(population, scores_proxies)
    fitness_list = fitness_evaluation(KTau_list, Num_proxy_list, args.fitness_gamma)

    [pbest_pools, pbest_KTau_pools, pbest_Num_proxy_pools, pbest_fitness_pools] = pbest_solution_pool_updating(current_population=[population, KTau_list, Num_proxy_list, fitness_list], pbest=None, args=args)
    [gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool] = gbest_solution_pool_updating(current_population=[population, KTau_list, Num_proxy_list, fitness_list], gbest=None, args=args)
    pbest_individuals, gbest_individuals = select_best_solutions(population, pbest_pools, gbest_pool, args)  # choose pbest and gbest from pbest_pools and gbest_pool for every particle

    save_population('population', population, KTau_list, Num_proxy_list, fitness_list, args, gen_no)

    plot_ = plot.Plot_(args)

    save_population('gbest', gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool, args, gen_no)
    plot_.show(np.array([Num_proxy_list, KTau_list]).T, np.array([gbest_Num_proxy_pool, gbest_KTau_pool]).T, i=gen_no, descriptions='Proxy Ensemble Search')

    gen_no += 1
    velocity_set = []
    for ii in range(len(population)):
        velocity_set.append([0.0] * len(population[ii]))

    for curr_gen in range(gen_no, args.num_generations):
        args.curr_gen = curr_gen
        population, velocity_set = evolve(population, gbest_individuals, pbest_individuals, gbest_pool, velocity_set, args)

        KTau_list, Num_proxy_list = performance_evaluation(population, scores_proxies)
        fitness_list = fitness_evaluation(KTau_list, Num_proxy_list, args.fitness_gamma)

        [pbest_pools, pbest_KTau_pools, pbest_Num_proxy_pools, pbest_fitness_pools] = pbest_solution_pool_updating(
                                        current_population=[population, KTau_list, Num_proxy_list, fitness_list],
                                        pbest=[pbest_pools, pbest_KTau_pools, pbest_Num_proxy_pools, pbest_fitness_pools],
                                        args=args)
        [gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool] = gbest_solution_pool_updating(
                                        current_population=[population, KTau_list, Num_proxy_list, fitness_list],
                                        gbest=[gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool],
                                        args=args)
        pbest_individuals, gbest_individuals = select_best_solutions(population, pbest_pools, gbest_pool, args)  # choose pbest and gbest from pbest_pools and gbest_pool for every particle

        logging.info('EVOLVE[%d-gen]-Finish the updating', curr_gen)

        logging.info('NASWOT, MeCo, Params, SNIP, NTK, SZiCo, Sweetimator, AZE, AZP')
        info_ = 'num_pbests in each pool: %s'%([len(pbest_pools[i]) for i in range(len(pbest_pools))])

        logging.info('gbest_pool:')
        for i in range(len(gbest_pool)):
            info_ = 'gBest, NASWOT:%s, MeCo:%s, Params:%s, SNIP:%s, NTK:%s, SZiCo:%s, Sweetimator:%s, AZE:%s, AZP:%s, KTau: %.4f, Num_proxy: %d' % (
            gbest_pool[i][0], gbest_pool[i][1], gbest_pool[i][2], gbest_pool[i][3], gbest_pool[i][4],
            gbest_pool[i][5], gbest_pool[i][6], gbest_pool[i][7], gbest_pool[i][8], gbest_KTau_pool[i], gbest_Num_proxy_pool[i])
            logging.info(info_)

        save_population('population', population, KTau_list, Num_proxy_list, fitness_list, args, curr_gen)
        # save_population('pbest', pbest_individuals, pbest_num_proxy, pbest_ktauSet, args, curr_gen)
        save_population('gbest', gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool, args, curr_gen)
        plot_.show(np.array([Num_proxy_list, KTau_list]).T, np.array([gbest_Num_proxy_pool, gbest_KTau_pool]).T, i=curr_gen, descriptions='Proxy Ensemble Search')

    end = time.time()
    logging.info('Total Search Time: %.2f seconds', (end - start))
    m, s = divmod(end - start, 60)
    h, m = divmod(m, 60)
    logging.info("%02dh:%02dm:%02ds", h, m, s)

    search_time = str("%02dh:%02dm:%02ds" % (h, m, s))
    logging.info('Begin to test the gBest')

    final_KTau_set, final_rho_set, Num_proxy_set, records = performance_test(gbest_pool)
    final_fitness_list = fitness_evaluation(KTau_list, Num_proxy_list, args.fitness_gamma)
    # logging.info("Final GBest: %s, Test KTau: %.4f, Test Rho: %.4f", gbest_individual, final_ktau, final_rho)
    save_population('final_test', gbest_pool, final_KTau_set, Num_proxy_set, final_fitness_list, args, -1, gbest_KTau_pool, search_time, final_rho_set)

    return records


def train_test_split(space_size):
    count = args.num_train_samples
    train_indices = [random.randint(0, space_size) for _ in range(count)]
    test_indices = list(set(range(space_size))-set(train_indices))
    random.shuffle(test_indices)

    return train_indices, test_indices

def create_directory():
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    os.makedirs(os.path.join(args.save_dir, 'imgs'))
    os.makedirs(os.path.join(args.save_dir, 'populations'))


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = args.GPU

    log_format = '%(asctime)s %(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S %p')

    # Reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    args.seed_benchmark = args.seed

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')

    if args.dataset == 'cifar10':
        args.data_loc = './data/CIFAR10_data/'
    elif args.dataset == 'cifar100':
        args.data_loc = './data/CIFAR100_data/'
    else:
        args.data_loc = './data/ImageNet16/'
    args.acc_type = 'x-valid'
    init_ptype = copy.deepcopy(args.ptype)
    init_dataset = copy.deepcopy(args.dataset)
    args.save_dir = './populations_' + init_ptype + '_' + init_dataset+ '_' + datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    create_directory()

    # args.trainval = True  # put before loading data
    search_space = searchspace.get_search_space(args)
    train_loader = datasets.get_data(args.dataset, args.data_loc, args.trainval, args.batch_size, args.augtype, args.repeat, args)
    os.makedirs(args.save_loc, exist_ok=True)
    filename = f'{args.save_loc}/{args.save_string}_{args.ptype}_{args.dataset}{"_" + args.init + "_" if args.init != "" else args.init}_{"_dropout" if args.dropout else ""}_{args.augtype}_{args.trainval}_{args.batch_size}_{args.seed}'
    accfilename = f'{args.save_loc}/{args.save_string}_accs_{args.ptype}_{args.dataset}_{args.trainval}'

    train_indices, test_indices = train_test_split(len(search_space))
    data_iterator = iter(train_loader)
    inputs, targets = next(data_iterator)

    args.trainval = True # put after loading data
    scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, val_accs = score_calculation(inputs, targets, train_indices)
    scores_proxies = [scores_NASWOT, scores_MeCo, scores_Params, scores_SNIP, scores_NTK, scores_SZiCo, scores_Sweetimator, scores_AZE, scores_AZP, val_accs]

    main()

