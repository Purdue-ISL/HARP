"""Finds the optimal MLU (Maximum Link Utilization) with Gurobi. Works on arrays only: no files, no command-line arguments."""
import numpy as np
from gurobipy import GRB, Model


class MLUSolver:
    """
    Minimizes the MLU over a fixed set of tunnels.

    The model is built once. Each call to solve only updates the demands and capacities, and Gurobi starts from the
    previous solution.
    """

    def __init__(self, paths_to_edges, num_paths_per_pair):
        """
        Args:
            paths_to_edges (scipy.sparse.csr_matrix): [P, E], 1 where a tunnel uses an edge. The K tunnels of a pair
                                                      are consecutive rows.
            num_paths_per_pair (int): K.
        """
        self.num_paths_per_pair = num_paths_per_pair
        num_tunnels, num_edges = paths_to_edges.shape
        num_pairs = num_tunnels // num_paths_per_pair

        self.model = Model("MLU")
        self.model.setParam(GRB.Param.OutputFlag, 0)
        self.model.setParam(GRB.Param.Threads, 4)
        traffic_on_tunnels = self.model.addMVar((num_pairs, num_paths_per_pair), lb=0.0, name="traffic_on_tunnels")
        self.mlu = self.model.addVar(lb=0.0, name="mlu")
        
        # The tunnels of each pair carry all of its demand. set_demands fills in the zeros.
        self.demand_constraints = self.model.addConstr(
            traffic_on_tunnels.sum(axis=1) == np.zeros(num_pairs), name="demand")

        # The traffic on each link is at most MLU * capacity. set_capacities replaces the ones.
        self.capacities = np.ones(num_edges)
        traffic_on_links = paths_to_edges.T @ traffic_on_tunnels.reshape(-1, 1)
        self.capacity_constraints = self.model.addConstr(
            traffic_on_links[:, 0] <= self.mlu * self.capacities, name="capacity")

        self.model.setObjective(self.mlu, GRB.MINIMIZE)
        self.model.update()

    def solve(self, tm, capacities):
        """
        Args:
            tm (np.ndarray): [P, 1], the demand of each tunnel's pair (each demand is repeated K times).
            capacities (np.ndarray): [E]. A failed link has capacity 0.

        Returns:
            float: The optimal MLU, or None if there is no solution, e.g., a failed link carries all tunnels of a pair.
        """
        self.set_demands(tm)
        self.set_capacities(capacities)
        self.model.optimize()
        return self.model.ObjVal if self.model.Status == GRB.OPTIMAL else None

    def set_demands(self, tm):
        self.demand_constraints.RHS = tm[::self.num_paths_per_pair, 0]

    def set_capacities(self, capacities):
        if np.array_equal(capacities, self.capacities):
            return
        self.capacities = capacities
        for constraint, capacity in zip(self.capacity_constraints.tolist(), capacities):
            self.model.chgCoeff(constraint, self.mlu, -capacity)
