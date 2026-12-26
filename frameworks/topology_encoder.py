"""Encodes a topology and its tunnels. Shared by HARP and any system built on the same embeddings."""
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GCNConv#, GINConv 

# Set Transformer
class TransformerModel(nn.Module):
    def __init__(self, in_dim: int, nhead: int, dim_feedforward: int,
                 nlayers: int, dropout: float = 0.0, activation="gelu"):
        super().__init__()
        
        encoder_layers = TransformerEncoderLayer(d_model=in_dim, nhead=nhead,
                            dim_feedforward=dim_feedforward, dropout=dropout,
                        batch_first=True, activation=activation)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        self.in_dim = in_dim
        
    def forward(self, src: Tensor, src_key_padding_mask: Tensor = None) -> Tensor:
        """
        Forward pass of the Transformer model.

        Args:
            src (torch.Tensor): Input tensor of shape (batch_size, seq_len, in_dim), 
                                representing the source sequences.
            src_key_padding_mask (torch.Tensor, optional): Mask tensor of shape (batch_size, seq_len) 
                                                        indicating which positions should be ignored 
                                                        in the source sequence. Default is None.

        Returns:
            torch.Tensor: Output tensor of the same shape as the input, after being passed through 
                        the Transformer encoder.
        """
        
        if src_key_padding_mask is not None:
            src_key_padding_mask = (~src_key_padding_mask)
        
        output = self.transformer_encoder(src, src_key_padding_mask=src_key_padding_mask)
        return output

# GNN of HARP
class GNN(nn.Module):
    def __init__(self, num_features, num_gnn_layers):
        super(GNN, self).__init__()
        self.num_features = num_features
                
        self.gnns = nn.ModuleList()
        for i in range(num_gnn_layers):
            if i == 0:
                self.gnns.append(GCNConv(num_features, num_features+1))
            elif i == 1:
                self.gnns.append(GCNConv(num_features+1, num_features+2))
            else:
                self.gnns.append(GCNConv(num_features+2, num_features+2))
        self.output_dim = num_gnn_layers*(self.num_features+2) - 1
        
        
        
    def forward(self, node_features, edge_index, capacities):
        """
        Forward pass of the GNN model.

        Args:
            node_features (torch.Tensor): Node features for each graph in the batch, 
                                        shape (batch_size, num_nodes, num_features).
            edge_index (torch.Tensor): Edge indices defining the graph connectivity, 
                                    shape (2, num_edges).
            capacities (torch.Tensor): Edge capacities for each graph in the batch, 
                                    shape (batch_size, num_edges).

        Returns:
            torch.Tensor: Edge embeddings for each edge in the graph, with capacities included, 
                        shape (batch_size, num_edges, output_dim).

        Process:
            1. Iterate over the batch of node features and capacities.
            2. For each graph in the batch:
                a. Pass the node features through each GNN layer (GCNConv), applying Leaky ReLU activation.
                b. Collect the intermediate node embeddings after each GNN layer.
                c. Concatenate node embeddings from all GNN layers if more than one GNN layer is used.
            3. Stack the node embeddings for all graphs in the batch.
            4. Expand edge_index to match the batch size, so it can be used for batch processing.
            5. Use the expanded edge_index to extract edge embeddings from the node embeddings.
            6. Sum the node embeddings corresponding to each edge and concatenate them with the edge capacities.
        """


        batch_size = node_features.shape[0]
        ne_list = []
        for i in range(batch_size):
            nf = node_features[i]
            caps = capacities[i]
            sample_ne_list = []
            for j, gnn in enumerate(self.gnns):
                if j == 0:
                    ne = gnn(nf, edge_index=edge_index, edge_weight=caps)
                else:
                    ne = gnn(ne, edge_index=edge_index, edge_weight=caps)
                ne = F.leaky_relu(ne, 0.02)
                # ne = F.silu(ne)
                sample_ne_list.append(ne)
            ne_list.append(torch.cat(sample_ne_list, dim=-1))
        node_embeddings = torch.stack(ne_list).contiguous()
        edge_index_expanded = edge_index.t().expand(batch_size, -1, -1)
        batch_size, num_nodes, feature_size = node_embeddings.shape
        _, num_edges, _ = edge_index_expanded.shape
        
        # Create a batch index
        batch_index = torch.arange(batch_size).view(-1, 1, 1)
        batch_index = batch_index.expand(-1, num_edges, 2)  # Repeat the batch index for each edge
        edge_embeddings = node_embeddings[batch_index, edge_index_expanded]
        capacities = capacities.unsqueeze(-1)
        edge_embeddings = edge_embeddings.sum(dim=-2)
        edge_embeddings = torch.cat((edge_embeddings, capacities), dim=-1)
        
        return edge_embeddings


class TopologyEncoder(nn.Module):
    """GNN over the topology, then a Set Transformer over the edges of each tunnel."""

    def __init__(self, num_gnn_layers, num_transformer_layers, num_heads=0, dropout=0.0):
        """num_heads=0 uses one head per 4 embedding dimensions, i.e., as many heads as GNN layers."""
        super().__init__()
        
        # Define the GNN
        self.gnn = GNN(2, num_gnn_layers)
        self.embed_dim = self.gnn.output_dim + 1 # +1 for the link capacity
        
        # CLS Token for the Set Transformer
        self.cls_token = nn.Parameter(torch.Tensor(1, self.embed_dim))
        nn.init.kaiming_normal_(self.cls_token, nonlinearity='relu')
        
        # Define the Set Transformer
        self.transformer = TransformerModel(in_dim=self.embed_dim, nhead=num_heads or self.embed_dim//4,
                            dim_feedforward=self.embed_dim, nlayers=num_transformer_layers,
                            dropout=dropout, activation="gelu")
        
    def forward(self, node_features, edge_index, capacities, edge_ids_dict_tensor,
                original_pos_edge_ids_dict_tensor, use_checkpoint=False):
        """
        Args:
            node_features (Tensor): [B, N, 2].
            edge_index (Tensor): [2, E].
            capacities (Tensor): [B, E].
            edge_ids_dict_tensor (dict): Tunnel length -> edge ids of the tunnels of that length.
            original_pos_edge_ids_dict_tensor (dict): Tunnel length -> positions of those tunnels among all P tunnels.
            use_checkpoint (bool): Use gradient checkpointing to save memory.

        Returns:
            Tensor: [B, P, Lmax+1, embed_dim]. Slot 0 is the tunnel embedding (CLS token), and the following
                    slots are its edge embeddings in path order. Unused slots are zero.
        """
        if use_checkpoint:
            edge_embeddings = checkpoint(self.gnn, node_features, edge_index, capacities, use_reentrant=False)
            return checkpoint(self.encode_tunnels, edge_embeddings, edge_ids_dict_tensor,
                              original_pos_edge_ids_dict_tensor, use_reentrant=False)
        
        edge_embeddings = self.gnn(node_features, edge_index, capacities)
        return self.encode_tunnels(edge_embeddings, edge_ids_dict_tensor, original_pos_edge_ids_dict_tensor)
    
    def encode_tunnels(self, edge_embeddings, edge_ids_dict_tensor, original_pos_edge_ids_dict_tensor):
        """Run the Set Transformer on each group of equal-length tunnels, so no attention mask is needed."""
        batch_size = edge_embeddings.shape[0]
        num_tunnels = sum(len(positions) for positions in original_pos_edge_ids_dict_tensor.values())
        num_slots = max(edge_ids_dict_tensor.keys()) + 1 # due to CLS token
        # Under autocast, store the embeddings in bfloat16: they are the largest tensor
        device_type = edge_embeddings.device.type
        dtype = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else edge_embeddings.dtype
        output = edge_embeddings.new_zeros((batch_size, num_tunnels, num_slots, self.embed_dim), dtype=dtype)
        
        for length in sorted(edge_ids_dict_tensor.keys()):
            tunnels = edge_embeddings[:, edge_ids_dict_tensor[length], :]
            cls_tokens = self.cls_token.expand(batch_size, tunnels.shape[1], 1, -1)
            tunnels = torch.cat((cls_tokens, tunnels), dim=-2)
            with sdpa_kernel([SDPBackend.MATH]):
                encoded = self.transformer(tunnels.flatten(0, 1))
            output[:, original_pos_edge_ids_dict_tensor[length], :length + 1, :] = encoded.reshape(tunnels.shape).to(dtype)
        
        return output
