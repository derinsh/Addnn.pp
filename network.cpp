#include "network.h"
#include <memory>
#include <vector>


// class Network {

//   Network ();
//   Network (int n_edges, int n_kernels) {

    
//   }

//   std::vector<std::unique_ptr<Tensor>> tensors;
//   std::vector<std::unique_ptr<Edge>> edges;

//   void add_edge (int in_dim, int out_dim) {

//     std::unique_ptr<Tensor> from = std::make_unique<Tensor> (in_dim); 
//     std::unique_ptr<Tensor> to = std::make_unique<Tensor> (in_dim);
//     tensors.push_back(from);
//     tensors.push_back(to);

//     auto edge = std::make_unique<Edge> (from.get(), to.get());
//   }
// };

Tensor::Tensor (int dim) {
    data = std::vector<float> (dim, 0.0);
  }

// Tensor::Tensor (std::vector<float> &data) {
//   this->data = data;
// }


Edge::Edge (Tensor* from, Tensor* to) {
  from_tensor = from;
  to_tensor = to;
}


