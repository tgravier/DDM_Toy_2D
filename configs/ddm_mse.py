from configs.base import Config


def get_config():

    cfg = Config()

    cfg.experiment_name = "ddm_mse"

    cfg.loss.beta = 2.0

    cfg.loss.lambda_ = 0.0

    cfg.loss.num_particles = 32

    cfg.training.num_steps = 100000

    cfg.training.batch_size = 128

    cfg.training.lr = 1e-3

    cfg.model.hidden_dim = 64

    return cfg
