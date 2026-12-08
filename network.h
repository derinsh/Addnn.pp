#ifndef _NETWORK_H
#define _NETWORK_H
#include <vector>

class Network;
class Tensor {
public:
  Tensor (int dim);
  Tensor (std::vector<float> &data);
  std::vector<float> data;
};

class Edge {
public:
  Edge (Tensor* from, Tensor* to);
  Tensor* from_tensor;
  Tensor* to_tensor;
};

#endif
