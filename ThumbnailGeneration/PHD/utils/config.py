import yaml

class Config:
    def __init__(self, path):
        with open(path) as f:
            cfg = yaml.safe_load(f)
        self._cfg_dict = cfg  
        for k, v in cfg.items():
            setattr(self, k, v)

    def __str__(self):
        return yaml.dump(self._cfg_dict, sort_keys=False)

    def __repr__(self):
        return self.__str__()
    
    def cfg_to_string(self, section: str): # 'dataset', 'model', 'train', 'loss'
        if section=='dataset':
            ignore_keys = ['root', 'path']
        else:
            ignore_keys = []

        items = []
        for k, v in self._cfg_dict[section].items():
            if any(ik in k.lower() for ik in ignore_keys):
                continue
            items.append(f"{k}={v}")
        return "|".join(sorted(items))

