#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "network.h"
#include "layer.h"
#include "feature.h"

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
  Layer hidden (10, 19, 0);
  Tensor output (19);

std::cout << output.data[0] << " " << output.data.size()
    << std::endl;


  hidden.forward(input.data, output.data);
  //output.data = hidden.out_vector;

  std::cout << output.data[1] << " " << output.data.size()
    << std::endl;

  return 0;
}
