import glob
import os


def get_feature_map(dataset):
    
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    feature_path = os.path.join(base_dir, 'preprocessed_data', dataset, 'list.txt')
    with open(feature_path, 'r') as feature_file:
        feature_list = [ft.strip() for ft in feature_file]

    return feature_list

    return feature_list
# graph is 'fully-connect'

def get_fc_graph_struc(dataset):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    feature_path = os.path.join(base_dir, 'preprocessed_data', dataset, 'list.txt')

    with open(feature_path, 'r') as feature_file:
        feature_list = [ft.strip() for ft in feature_file]

    struc_map = {ft: [other for other in feature_list if other != ft] for ft in feature_list}
    return struc_map



def get_prior_graph_struc(dataset):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    feature_path = os.path.join(base_dir, 'preprocessed_data', dataset, 'features.txt')

    with open(feature_path, 'r') as feature_file:
        feature_list = [ft.strip() for ft in feature_file]

    struc_map = {}
    for ft in feature_list:
        struc_map[ft] = []
        for other_ft in feature_list:
            if dataset.lower() in ['wadi', 'wadi2']:
                # Group based on prefix (e.g., 1_xxx)
                if other_ft != ft and other_ft[0] == ft[0]:
                    struc_map[ft].append(other_ft)
            elif dataset.lower() == 'swat':
                # Group based on device type (e.g., FIT101, PV101 -> last 3 chars are sensor ID)
                if other_ft != ft and other_ft[-3:] == ft[-3:]:
                    struc_map[ft].append(other_ft)

    return struc_map


if __name__ == '__main__':
    dataset = 'SWaT'
    print(get_feature_map(dataset))
    print(get_fc_graph_struc(dataset))