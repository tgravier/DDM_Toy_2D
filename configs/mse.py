from configs.base import Config


def get_config():

    cfg = Config()

    cfg.experiment_name = "mse"

    cfg.training.batch_size = 128

    cfg.model.hidden_dim = 64

    return cfg