import random
import copy
import numpy as np


def diversity_aware_sampling(args):
    nums_inactives = list(range(0, args.particle_length))
    remaining_inactives = [np.random.randint(0, args.particle_length) for _ in range(args.pop_size - args.particle_length)]
    nums_inactives.extend(remaining_inactives)
    np.random.shuffle(nums_inactives)
    return nums_inactives

def initialize_population(args):
    population = []
    nums_inactives = diversity_aware_sampling(args)

    for k in range(args.pop_size):
        particle_inactive = [0.0] * nums_inactives[k]
        particle = [round(random.uniform(-10, 10),4) for _ in range(args.particle_length-nums_inactives[k])]
        particle.extend(particle_inactive)
        np.random.shuffle(particle)
        population.append(particle)
    return population

def fitness_evaluation(KTau_list, Num_proxy_list, fitness_gamma):
    Fitness = []
    for (KT, Num_proxy) in zip(KTau_list, Num_proxy_list):
        Fitness.append(KT-fitness_gamma*Num_proxy)
    return Fitness

def pbest_solution_pool_updating(current_population, pbest, args):
    # standard pbest updating, each particle only have one pbest (with the highest fitness)
    [population, KTau_list, Num_proxy_list, fitness_list] = current_population
    pbest_pools, pbest_KTau_pools, pbest_Num_proxy_pools, pbest_fitness_pools = [], [], [], []
    if not pbest:  # initialization
        for individual, KTau, Num_proxy, fitness in zip(population, KTau_list, Num_proxy_list, fitness_list):
            pbest_pools.append(copy.deepcopy([individual]))
            pbest_KTau_pools.append(copy.deepcopy([KTau]))
            pbest_Num_proxy_pools.append(copy.deepcopy([Num_proxy]))
            pbest_fitness_pools.append(copy.deepcopy([fitness]))
    else:
        # compare the fitness, choose the better one
        [pbest_pools, pbest_KTau_pools, pbest_Num_proxy_pools, pbest_fitness_pools] = pbest
        for i, [individual, KTau, Num_proxy, fitness] in enumerate(zip(population, KTau_list, Num_proxy_list, fitness_list)):
            pbest_pool_i, pbest_KTau_pool_i, pbest_Num_proxy_pool_i, pbest_fitness_pool_i = pbest_pools[i], pbest_KTau_pools[i], pbest_Num_proxy_pools[i], pbest_fitness_pools[i]
            if fitness >= pbest_fitness_pool_i[0]:
                pbest_pools[i] = copy.deepcopy([individual])
                pbest_KTau_pools[i] = copy.deepcopy([KTau])
                pbest_Num_proxy_pools[i] = copy.deepcopy([Num_proxy])
                pbest_fitness_pools[i] = copy.deepcopy([fitness])
    return [pbest_pools, pbest_KTau_pools, pbest_Num_proxy_pools, pbest_fitness_pools]

def gbest_solution_pool_updating(current_population, gbest, args):
    # different gbest_pool updating method, store the best solutions under different Num_proxies, that is the pool size is fixed as 9
    [population, KTau_list, Num_proxy_list, fitness_list] = current_population
    if not gbest:
        # initialization, store the solutions with the best fitness for each num_proxies
        group_best = group_population(population, [KTau_list, Num_proxy_list, fitness_list])
        gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool = [], [], [], []
        for num_proxy in group_best:
            gbest_pool.append(group_best[num_proxy]['particle'])
            gbest_KTau_pool.append(group_best[num_proxy]['KTau'])
            gbest_Num_proxy_pool.append(num_proxy)
            gbest_fitness_pool.append(group_best[num_proxy]['fitness'])
    else:
        [gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool] = gbest
        population_ = copy.deepcopy(population)
        KTau_list_ = copy.deepcopy(KTau_list)
        Num_proxy_list_ = copy.deepcopy(Num_proxy_list)
        fitness_list_ = copy.deepcopy(fitness_list)

        population_.extend(gbest_pool)
        KTau_list_.extend(gbest_KTau_pool)
        Num_proxy_list_.extend(gbest_Num_proxy_pool)
        fitness_list_.extend(gbest_fitness_pool)
        group_best = group_population(population_, [KTau_list_, Num_proxy_list_, fitness_list_])

        gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool = [], [], [], []
        for num_proxy in group_best:
            gbest_pool.append(group_best[num_proxy]['particle'])
            gbest_KTau_pool.append(group_best[num_proxy]['KTau'])
            gbest_Num_proxy_pool.append(num_proxy)
            gbest_fitness_pool.append(group_best[num_proxy]['fitness'])
    return [gbest_pool, gbest_KTau_pool, gbest_Num_proxy_pool, gbest_fitness_pool]

def group_population(population, objectives):
    population_ = copy.deepcopy(population)
    objectives_ = copy.deepcopy(objectives)
    [KTau_list, Num_proxy_list, fitness_list] = objectives_
    best_population = {}
    for i in range(len(population_)):
        num_proxy = int(Num_proxy_list[i])
        KTau = KTau_list[i]
        fitness = fitness_list[i]
        particle = population_[i]
        if num_proxy not in best_population or fitness > best_population[num_proxy]['fitness']:
            best_population[num_proxy] = {'particle': particle, 'KTau': KTau, 'fitness': fitness}
    return best_population

def binary_hamming_distance_selected(list1, list2, threshold):
    # dimension-wise, return a list
    arr1, arr2 = copy.deepcopy(np.array(list1)), copy.deepcopy(np.array(list2))
    # arr2 (gbest solution) is already sparsified
    bin_arr1, bin_arr2 = np.where(np.abs(arr1) <= threshold, 0, 1), np.where(np.abs(arr2) == 0, 0, 1)
    mask = (bin_arr1 == 0)
    hamming_dist_selected = (bin_arr1[mask] != bin_arr2[mask])
    return hamming_dist_selected*1  # transfer bool array to binary int array

def select_best_solutions(population, pbest_pools, gbest_pool, args):
    # choose pbest and gbest from pbest_pools and gbest_pool for every particle
    pbest_individuals, gbest_individuals = [], []
    pbest_pools, gbest_pool = copy.deepcopy(pbest_pools), copy.deepcopy(gbest_pool)
    for i, (individual, pbest_pool_i) in enumerate(zip(population, pbest_pools)):
        # see hamming distance of binarized solution, choose one from pbest_pool_i and gbest_pool
        #random selection
        pbest_individuals.append(random.choice(pbest_pool_i))
        gbest_individuals.append(random.choice(gbest_pool))

    return pbest_individuals, gbest_individuals


def evolve(population, gbest_individuals, pbest_individuals, gbest_pool, velocity_set, args):
    offspring = []
    new_velocity_set = []
    for i,particle in enumerate(population):

        if np.ndim(gbest_individuals) > 1:
            new_particle, new_velocity = pso_evolve(particle, gbest_individuals[i], pbest_individuals[i], gbest_pool, velocity_set[i], args)
        else:
            new_particle, new_velocity = pso_evolve(particle, gbest_individuals, pbest_individuals[i], gbest_pool, velocity_set[i], args)
        offspring.append(new_particle)
        new_velocity_set.append(new_velocity)
    return offspring, new_velocity_set


def pso_evolve(particle, gbest, pbest, gbest_pool, velocity, args):
    lower_bound, upper_bound = -10.0, 10.0
    w_min, w_max, c1_min, c1_max, c2_min, c2_max = 0.1, 0.9, args.cmin, args.cmax, args.cmin, args.cmax
    w = w_max - (w_max-w_min)*args.curr_gen/args.num_generations
    c1 = c1_max - (c1_max-c1_min)*args.curr_gen/args.num_generations
    c2 = c2_min + (c2_max-c2_min)*args.curr_gen/args.num_generations

    cur_len = len(particle)
    # 1.velocity calculation
    r1 = np.random.random(cur_len)
    r2 = np.random.random(cur_len)
    new_velocity = np.asarray(velocity) * w + c1 * r1 * (np.asarray(pbest) - np.asarray(particle)) + c2 * r2 * (np.asarray(gbest) - np.asarray(particle))

    # boundary handling
    updated_velocity = []
    for i,vel in enumerate(new_velocity):
        if vel < -args.vel_max:
            updated_velocity.append(-args.vel_max)
        elif vel > args.vel_max:
            updated_velocity.append(args.vel_max)
        else:
            updated_velocity.append(vel)

    #2. particle updating
    new_particle = list(particle + np.array(updated_velocity))

    #3. calculating the adaptive sparsification probability
    adaptive_sparsification_probability = obtain_adaptive_sparsification_probability(new_particle, gbest_pool, args)

    # 4.outlier handling - maintain the particle and velocity within their valid ranges
    updated_particle = []
    j = 0 # accumulate number of dimensions that can be sparified (i.e., with value <= sparsification_trigger_threshold)
    for i in range(cur_len):
        if new_particle[i] <= lower_bound:
            updated_particle.append(lower_bound)
        elif new_particle[i] >= upper_bound:
            updated_particle.append(upper_bound)
        elif abs(new_particle[i]) <= args.sparsification_trigger_threshold:
            p_ = np.random.random()
            if np.ndim(adaptive_sparsification_probability) > 0:    # dimension-wise probability
                p_sparse = adaptive_sparsification_probability[j]
            else:
                p_sparse = adaptive_sparsification_probability

            if p_ <= p_sparse:
                updated_particle.append(0)
            else:
                updated_particle.append(round(new_particle[i], 4))
            j += 1

        else:
            updated_particle.append(round(new_particle[i], 4))

    # correct outlier (i.e., zero vector)
    if sum(updated_particle) == 0:
        updated_particle = [round(random.uniform(lower_bound, upper_bound), 4) for _ in range(args.particle_length)]

    return updated_particle, updated_velocity



def obtain_adaptive_sparsification_probability(new_particle, solution_pool_i, args):
    new_particle = copy.deepcopy(new_particle)

    h = len(solution_pool_i)
    num_potential_sparisification = np.sum(np.abs(np.array(new_particle)) <= args.sparsification_trigger_threshold)

    hamming_dist_selected_sum = np.zeros(num_potential_sparisification)
    for solution in solution_pool_i:
        hamming_dist_selected = binary_hamming_distance_selected(new_particle, solution, args.sparsification_trigger_threshold)
        hamming_dist_selected_sum += hamming_dist_selected
    adaptive_sparsification_probability = 1 - (hamming_dist_selected_sum / h)
    return adaptive_sparsification_probability


def save_population(type, population, KTau_list, Num_proxy_list, fitness_list, args, gen_no, eval_ktau=None, search_time=None, rho_list=None):
    file_name = args.save_dir+'/populations/' + type + '_%02d.txt' % (gen_no)
    _str = save_pop(population, KTau_list, Num_proxy_list, fitness_list, gen_no, eval_ktau, search_time, rho_list)
    with open(file_name, 'w') as f:
        f.write(_str)

def save_pop(population, KTau_list, Num_proxy_list, fitness_list, gen_no, eval_ktau, time, rho_list):
    pop_str = []
    for id, particle in enumerate(population):
        _str = []
        _str.append('indi:%02d' % (id))
        _str.append('particle:%s' % (','.join(list(map(str, particle)))))
        _str.append('Num_active_proxies:%d' % (Num_proxy_list[id]))
        if not gen_no == -1:
            _str.append('KTau:%.4f' % (KTau_list[id]))
        else:
            _str.append('KTau_list:%s' % (','.join(list(map(str, KTau_list[id])))))
            _str.append('rho_list:%s' % (','.join(list(map(str, rho_list[id])))))
        _str.append('Fitness:%.4f' % (fitness_list[id]))
        if eval_ktau:
            _str.append('eval_ktau on the target task:%s' % (eval_ktau))
        if time:
            _str.append('search time:%s' % (time))

        particle_str = '\n'.join(_str)
        pop_str.append(particle_str)
        pop_str.append('-' * 100)
    return '\n'.join(pop_str)
