#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "network.h"
#include "layer.h"
#include "feature.h"

using std::cout, std::endl;

int main(int argc, char *argv[]) {

  std::string filename;
  
  if (argc < 2 || (filename = argv[1]).empty()) {

    std::cout << "No dataset!" << std::endl;
    return 1;
  }

  std::ifstream file(filename);

  std::vector<IntFeature> infeats;
  std::vector<IntFeature> outfeats;

  if (file.is_open()) {

    std::string line;
    while (std::getline(file, line)) {

      std::istringstream ss (line);
      int x, y, z;
      if (ss >> x >> y >> z) {

        infeats.push_back(IntFeature (x, y) );
        outfeats.push_back(IntFeature(z));
      }
    }
  }
  std::cout << infeats[0].feature.size() << std::endl;

  Tensor input (infeats[0].feature);
  Layer hidden_layer (10, 32, 1);
  Tensor h1 (32);
  Relu relu_layer (32);
  Tensor h2 (32);
  Layer linear (32, 19, 1);
  Tensor logits (19);
  Softmax soft (19);
  Tensor output (19);
  Loss loss_layer (19);
  Tensor loss (1);
  

  std::cout << output.data[0] << " " << output.data.size()
    << std::endl;


  hidden_layer.forward(input.data, h1.data);
  relu_layer.forward(h1.data, h2.data);
  linear.forward(h2.data, logits.data);
  soft.forward(logits.data, output.data);
  //output.data = hidden.out_vector;

  for (float &h : h2.data) {
    cout << h << endl;
  }

  for (float &logit : logits.data) {
    std::cout << logit << std::endl;
  }

  std::cout << output.data[1] << " " << logits.data[0]
    << std::endl;

  return 0;
}
