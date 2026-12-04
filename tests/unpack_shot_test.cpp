#include <cassert>
#include <cstdint>
#include <vector>

void unpack_shot(const uint8_t* bytes, size_t num_detectors, std::vector<int8_t>& output){
    for (size_t k = 0; k < num_detectors; k++){
        output[k] = (bytes[k / 8] >> (k % 8)) & 1;
    }
}

int main(){
    const size_t num_detectors = 11;

    //test 1: All padding bits set (0xF8 = 0b11111000), valid detectors all 0
    {
        const uint8_t bytes[2] = {0x00, 0xF8};
        std::vector<int8_t> output(16, -1);
        unpack_shot(bytes, num_detectors, output);

        for (size_t k = 0; k < 11; k++){
          assert(output[k] == 0);  
        } 
        for (size_t k = num_detectors; k < output.size(); k++){
          assert(output[k] == -1);  
        } 
    }

    //test 2: Last valid detector (at index 10) + all 5 padding bits set (0xFC = 0b11111100)
    {
        const uint8_t bytes[2] = {0x00, 0xFC};
        std::vector<int8_t> output(16, -1);
        unpack_shot(bytes, num_detectors, output);

        for (size_t k = 0; k < 10; k++){
          assert(output[k] == 0);  
        } 
        assert(output[10] == 1);
        for (size_t k = 11; k < 16; k++){
          assert(output[k] == -1);  
        }
      }
      //test 3: Extract 3-byte boundary (for 24 detectors) 0, 7 and 8 firing only
    {
      
      const uint8_t bytes[3] = {0x81, 0x01, 0x00};
      std::vector<int8_t> output(32, -1);
      unpack_shot(bytes, 24, output);

      for (size_t k = 0; k < 24; k++){
        int8_t expected = (k == 0 || k == 7 || k == 8) ? 1 : 0;
        assert(output[k] == expected);
      }
      //verify trailing buffer beyond byte 2 remains untouched
      for (size_t k = 24; k < 32; k++){
        assert(output[k] == -1);
      }
    }

    //test 4: 120-detectors, which takes 15 packed-bytes. Expecting only detector 119 to be 1
    {

      uint8_t bytes[15] = {};
      bytes[14] = 0x80;
      std::vector<int8_t> output(120, -1);
      unpack_shot(bytes, 120, output);

      for (size_t k = 0; k < 120; k++){
        const int expected = (k == 119) ? 1 : 0;
        assert(output[k] == expected);
      }
    }
    return 0;
}
