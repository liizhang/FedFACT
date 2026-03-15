import argparse
from config import *

def arg_parser():
    parser = argparse.ArgumentParser()

    # Algoritha
    parser.add_argument('--algorithm', help = 'name of algorithm, chosen from: fedavg, fedfactin, fedfactpost',
                        type = str, choices = OPTIMIZERS, default = 'fedfactpost')
    parser.add_argument('--num_users', help = 'number of users', 
                        type = int, default = 5)
    
    # data set
    parser.add_argument('--data', help = 'name of dataset',
                        type = str, default = 'adult')

    parser.add_argument('--data setting', help = 'operations on raw datas to generate decentralized data set; input a dict',
                        type = dict, default = {'sensitive_attr': 'sex', 'dirichlet':True, 'by sensitive':True, 'alpha': 0.5, 'generate': True, 'data_num':20000})
    
    parser.add_argument('--seed', help = 'operations on raw datas to generate decentralized data set; input a dict',
                        type = int, default = 111)
    
    # model
    parser.add_argument('--model', help = 'name of local model;',
                        type = str, choices = MODELS, default = 'logistic')
    parser.add_argument('--criterion', help = 'name of loss function, chosen from: binary, multiclass, regression',
                        type = str, choices = CRITERIA, default = 'multiclass')
    parser.add_argument('--wd', help = 'weight decay parameter;',
                        type = float, default = 1e-4)
    parser.add_argument('--gpu', help = 'use gpu (default: True)',
                        default = True, action = 'store_true')

    # federated arguments
    parser.add_argument('--server', help = 'type of server',
                        type = str, default = 'server', choices = SERVERS)
    parser.add_argument('--num_round', help = 'number of rounds to simulate',
                        type = int, default = 40)
    parser.add_argument('--eval_round', help = 'evaluate every ___ rounds',
                        type = int, default = 1)
    parser.add_argument('--clients_per_round', help = 'number of clients selected per round',
                        type = int, default = 100)
    parser.add_argument('--batch_size', help = 'batch size when clients train on data',
                        type = int, default = 1024)
    parser.add_argument('--num_epoch', help = 'number of rounds for solving the personalization sub-problem when clients train on data',
                        type = int, default = 1)
    parser.add_argument('--num_local_round', help = 'number of local rounds for local update',
                        type = int, default = 40)
    parser.add_argument('--local_lr', help = 'learning rate for local update',
                        type = float, default = 0.008)
    parser.add_argument('--local_optimizer', help = 'optimizer for local training',
                        type = str, default = 'adam')
    parser.add_argument('--test_local', help = 'if test model with local params',
                        type = bool, default = False)
    parser.add_argument('--print_result', help = 'if print the result',
                        type = bool, default = True)
    ## Fairness
    parser.add_argument('--fairness_measure', help = 'fairness measure',
                        type = list, default = ['DP','EO','EOP'])
    parser.add_argument('--fairness_type', help = 'type OF fairness measure, chosen from binary, multiclass',
                        type = str, default = 'binary')
    
    # arguments for federated algorithm

    ## FedAvg
    parser.add_argument('--aggr', help = 'aggregation method',
                        type = str, default = 'mean')
    parser.add_argument('--simple_average', help = 'if simple average used',
                        type = str, default = True)
    parser.add_argument('--weight_aggr', help = 'weighted aggregation',
                        type = float, default = False)
    parser.add_argument('--beta', help = 'model params momentum',
                        type = float, default = 0.95)
    
    
    ## FedFACT
    parser.add_argument('--fairness_constraints', help = 'fairness constraints, chosen from DP, EO for binary cases, DP, EOP for multiclass cases',
                        type = str, default = 'DP')
    parser.add_argument('--global_constraints', help = 'constraints for global fairness level',
                        type = float, default = 0.01)
    parser.add_argument('--local_constraints', help = 'constraints for local fairness level',
                        type = float, default = 0.01)
    # parser.add_argument('--fairness_constraints', help = 'fairness constraints',
    #                     type = dict, default = {'fairness_measure':'DP', 'global':0.01, 'local': 0.01})

    # In
    parser.add_argument('--ensemble_params_lr', help = 'personalzied parameter',
                        type = float, default = 0.3)
    parser.add_argument('--dual_params_lr', help = 'personalzied parameter',
                        type = float, default = 0.03)
    parser.add_argument('--dual_params_bound', help = 'personalzied parameter',
                        type = float, default = 10)
    # POST
    parser.add_argument('--softmax_beta', help = 'beta',
                        type = float, default = 10)
    parser.add_argument('--post_local_round_mu', help = 'local round',
                        type = int, default = 200)
    parser.add_argument('--post_local_round_lamb', help = 'local round',
                        type = int, default = 40)
    parser.add_argument('--post_round', help = 'local round',
                        type = int, default = 30)
    parser.add_argument('--pretrain_round', help = 'model pretrain round',
                        type = int, default = 1)
    parser.add_argument('--post_lr', help = 'lr',
                        type = float, default = 0.005)
    parser.add_argument('--calibration', help = 'calibration',
                        type = float, default = True)
    parser.add_argument('--fair_save', help = 'save the result',
                        type = float, default = True)
    
    
    args = parser.parse_args()

    return args