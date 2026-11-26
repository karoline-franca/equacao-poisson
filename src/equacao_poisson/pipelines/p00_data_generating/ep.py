"""
Classe para resolver a equação de Poisson 2D (adimensional) usando o método
pseudo-espectral de Galerkin-Colocação com polinômios de Chebyshev.
Sistema: ∇²φ̃ = -ρ̃,  φ̃ = g̃ em ∂Ω
"""

import numpy as np
from .me import PoissonSpectral2D


class PoissonEletrostatico:
    """
    Resolve ∇²φ̃ = -ρ̃ (adimensional) para uma ou várias distribuições de carga.
    A adimensionalização absorve ε₀ na escala do potencial (φ = φ̃·φ₀).
    """

    def __init__(self, device='cpu'):
        self.device = device
        self.solver = PoissonSpectral2D(device=device)

    def resolve(self, densidade_carga, condicao_contorno, params):
        """
        Args:
            densidade_carga: função ρ̃(x,y) OU lista de funções
            condicao_contorno: função g̃(x,y) OU função única (replicada)
            params: dict com 'N', 'dominio'
        Returns:
            dict com 'potencial', 'cargas', 'x', 'y', 'N', 'dominio',
                 'residuos', 'n_cargas', 'params_carga'
        """
        
        if callable(densidade_carga):
            densidade_carga = [densidade_carga]
        n_cargas = len(densidade_carga)

        if callable(condicao_contorno):
            condicao_contorno = [condicao_contorno] * n_cargas
        assert len(condicao_contorno) == n_cargas, \
            f"BC: {len(condicao_contorno)} != cargas: {n_cargas}"

        solucoes = [
            self.solver.solve(rho, bc, params)
            for rho, bc in zip(densidade_carga, condicao_contorno)
        ]

        return {
            'potencial': np.stack([s['phi'] for s in solucoes]),
            'cargas':    np.stack([s['rho'] for s in solucoes]),
            'residuos':  np.array([s['residuo'] for s in solucoes]),
            'x': solucoes[0]['x'],
            'y': solucoes[0]['y'],
            'N': solucoes[0]['N'],
            'dominio': solucoes[0]['dominio'],
            'n_cargas': n_cargas,
        }