# Global parameters

MODELS = ['logistic', '2nn', '1nn', 'resnet']

ALGORITHMS_MAPPING = {'fedavg': 'FedAvg',
                       'fedfactin':"FedFACT_In",
                       'fedfactpost':"FedFACT_Post"}

OPTIMIZERS = ALGORITHMS_MAPPING.keys()

CRITERIA = ['celoss', 'mseloss']

ATTACKS = ['same_value', 'sign_flip', 'gaussian', 'data_poison']

SERVERTYPE = {'server': 'Server',
                'robust_server': 'RobustServer',
                'server_sketch': 'ServerSketch',
                'server_lg': 'ServerLg',
                'server_local': 'ServerLocal',
                'server_lbgm': 'ServerLBGM',
                'server_gradient': 'ServerGradient'}
SERVERS = SERVERTYPE.keys()

AGGR = ['mean', 'median', 'krum']