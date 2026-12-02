import unittest

import torch

from archigan.config import ModelConfig
from archigan.models import Discriminator, Generator


class ModelTests(unittest.TestCase):
    def test_generator_and_discriminator_shapes(self) -> None:
        config = ModelConfig(latent_dim=16, base_channels=4)
        generator = Generator(config)
        discriminator = Discriminator(config)
        generated = generator(torch.randn(2, config.latent_dim))
        self.assertEqual(tuple(generated.shape), (2, 1, 32, 32, 32))
        self.assertEqual(tuple(discriminator(generated).shape), (2,))


if __name__ == "__main__":
    unittest.main()
