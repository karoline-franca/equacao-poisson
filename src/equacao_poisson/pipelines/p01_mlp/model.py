import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dims=None,
        output_dim=None,
        activation='relu',
        seed=None
    ):

        super().__init__()

        if seed is not None:

            torch.manual_seed(seed)

            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        if hidden_dims is None:
            hidden_dims = []

        if output_dim is None:
            output_dim = input_dim

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = list(hidden_dims)

        if input_dim <= 0 or output_dim <= 0:
            raise ValueError(
                "As dimensões de entrada e saída devem ser positivas."
            )

        if any(dim <= 0 for dim in self.hidden_dims):
            raise ValueError(
                "As dimensões das camadas ocultas devem ser positivas."
            )

        self.activation_name = activation.lower()

        activation_functions = {
            'sigmoid': nn.Sigmoid,
            'relu': nn.ReLU,
            'tanh': nn.Tanh,
        }

        if self.activation_name not in activation_functions:
            raise ValueError(
                f"Ativação inválida: {activation}"
            )

        layers = []

        prev_dim = input_dim

        for hidden_dim in self.hidden_dims:

            layers.append(
                nn.Linear(
                    prev_dim,
                    hidden_dim,
                    bias=False
                )
            )

            layers.append(
                activation_functions[self.activation_name]()
            )

            prev_dim = hidden_dim

        layers.append(
            nn.Linear(
                prev_dim,
                output_dim,
                bias=False
            )
        )

        self.network = nn.Sequential(*layers)

        self._initialize_weights()


    def _initialize_weights(self):

        linear_layers = [
            m for m in self.network
            if isinstance(m, nn.Linear)
        ]

        for i, m in enumerate(linear_layers):

            camada_saida = (i == len(linear_layers) - 1)

            if self.activation_name == 'relu' and not camada_saida:

                nn.init.kaiming_uniform_(
                    m.weight,
                    nonlinearity='relu'
                )

            else:

                nn.init.xavier_uniform_(
                    m.weight
                )

            if m.bias is not None:
                nn.init.zeros_(m.bias)


    def forward(self, x):

        return self.network(x)


    def predict_potential(self, rho):

        self.eval()

        rho = np.asarray(rho)

        shape_original = rho.shape

        if rho.ndim not in (1, 2, 3):
            raise ValueError(
                "A densidade deve possuir uma, duas ou três dimensões."
            )

        if rho.ndim == 3 and rho.shape[0] != 2:
            raise ValueError(
                "O sistema acoplado deve possuir dois campos."
            )

        if rho.size != self.input_dim:
            raise ValueError(
                f"Entrada esperada: {self.input_dim} pontos. "
                f"Entrada recebida: {rho.size} pontos."
            )

        if self.output_dim != rho.size:
            raise ValueError(
                "A saída não possui o mesmo tamanho da entrada."
            )

        if not np.isfinite(rho).all():
            raise ValueError(
                "As densidades contêm NaN ou infinito."
            )

        parametro = next(self.parameters())

        device = parametro.device
        dtype = parametro.dtype

        with torch.no_grad():

            x = torch.as_tensor(
                rho.ravel(order='C'),
                dtype=dtype,
                device=device
            ).unsqueeze(0)

            output = self.forward(x)

            output = (
                output.cpu()
                .numpy()
                .flatten()
            )

        return output.reshape(
            shape_original,
            order='C'
        )


    def predict_potential_batch(self, rho_batch):

        self.eval()

        rho_batch = np.asarray(rho_batch)

        shape_original = rho_batch.shape

        if rho_batch.ndim not in (2, 3, 4):
            raise ValueError(
                "O batch deve possuir duas, três ou quatro dimensões."
            )

        if rho_batch.ndim == 4 and rho_batch.shape[1] != 2:
            raise ValueError(
                "Cada sistema acoplado deve possuir dois campos."
            )

        n = shape_original[0]

        if n == 0:
            raise ValueError(
                "O batch não pode estar vazio."
            )

        rho_flat = rho_batch.reshape(
            n,
            -1,
            order='C'
        )

        if rho_flat.shape[1] != self.input_dim:
            raise ValueError(
                f"Cada sistema deve possuir "
                f"{self.input_dim} pontos."
            )

        if self.output_dim != rho_flat.shape[1]:
            raise ValueError(
                "A saída não possui o mesmo tamanho da entrada."
            )

        if not np.isfinite(rho_flat).all():
            raise ValueError(
                "As densidades contêm NaN ou infinito."
            )

        parametro = next(self.parameters())

        device = parametro.device
        dtype = parametro.dtype

        with torch.no_grad():

            x = torch.as_tensor(
                rho_flat,
                dtype=dtype,
                device=device
            )

            outputs = self.forward(x)

            outputs = outputs.cpu().numpy()

        return outputs.reshape(
            shape_original,
            order='C'
        )