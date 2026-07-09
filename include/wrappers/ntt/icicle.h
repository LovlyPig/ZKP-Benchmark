#pragma once

#include "ntt_interface.h"
#include "../../benchmark.h"
#include <cstring>
#include <iostream>
#include <vector>

#include "icicle/runtime.h"
#include "icicle/ntt.h"
#include "icicle/curves/params/bls12_381.h"
#include "icicle/backend/ntt_config.h"

// Icicle 和 Sppark/Bellperson/arkworks 使用的单位原根(primitive root of unity)不同！

// Define namespace
using scalar_t = bls12_381::scalar_t;

// Sppark/Bellperson/arkworks-compatible forward roots of unity for BLS12-381 Fr.
// These are in Montgomery form (matching Icicle's scalar_t internal representation).
// Index k gives the primitive 2^k-th root of unity.
static const uint64_t kSpparkRoots[33][4] = {
    {0x00000001fffffffeULL, 0x5884b7fa00034802ULL, 0x998c4fefecbc4ff5ULL, 0x1824b159acc5056fULL},
    {0xfffffffd00000003ULL, 0xfb38ec08fffb13fcULL, 0x99ad88181ce5880fULL, 0x5bc8f5f97cd877d8ULL},
    {0xf3b05674aa89cfb1ULL, 0x072f01406006b9feULL, 0xce9a0dbf25667a26ULL, 0x4d2ce4052d598374ULL},
    {0x6ecf49952c42eff8ULL, 0x6ec1fa834d5dfa57ULL, 0x3ff5cf385656b15cULL, 0x54b80267229e031bULL},
    {0x1acf64e488202b65ULL, 0x5b18b637819f004fULL, 0xee649cab3107fdf5ULL, 0x27a8543dce9012a0ULL},
    {0x30c78850dd04d52fULL, 0xe27f8794adaddbcbULL, 0x0a59f321ae22c531ULL, 0x1958b127ba7f8ca3ULL},
    {0xbcf7e31ae8d6f162ULL, 0x15d1c587662fc7a4ULL, 0xb7ed5ecd71278a57ULL, 0x329d0d9340ccecb3ULL},
    {0xdaf6401c4aed2336ULL, 0xa14c0cba41de4f6aULL, 0xdfdc7d04fc7f2e5bULL, 0x6f61ff4e296cff18ULL},
    {0xb4b87dd6a9d4956cULL, 0x6a51d0bcd1482f03ULL, 0x7e8146f7e0dbcb1eULL, 0x21f4b238cccb85aeULL},
    {0x1ff70724b651888bULL, 0xcd8166cbe56a5af4ULL, 0xe4a992a398e1e256ULL, 0x5705ea3686fd3b03ULL},
    {0xa4a6e37a36d7822aULL, 0xfc83a2ce8787e5f1ULL, 0xe89553dae7ea8f80ULL, 0x6f6d38bb2a92ff1aULL},
    {0xf4a46fbb8dc619e5ULL, 0x82fa97dcb8e77487ULL, 0xaf909c5bf198f018ULL, 0x00edba7d83a038faULL},
    {0xf2df262c09458a39ULL, 0x048cdf5b99dff177ULL, 0x16857bc5c7cce57bULL, 0x043b3dbca4a915aeULL},
    {0xa33d279ff0ccffc9ULL, 0x41fac79f59e91972ULL, 0x065d227fead1139bULL, 0x71db41abda03e055ULL},
    {0x9e468a30f2a9a5d6ULL, 0x1fe34726ca6bcf1bULL, 0x54a621ae87eb73acULL, 0x100a9d2ebfd61a47ULL},
    {0x6ebe497bf4e11f70ULL, 0x1533f4823c55cafcULL, 0x66a7f2da7eb4d017ULL, 0x5b6be79ab07f3e81ULL},
    {0x4526e48b11c947f9ULL, 0xccc36140c614d3aaULL, 0xf2e56f1a03cd5f24ULL, 0x57db5a4c159e0248ULL},
    {0x860cb52e2d964320ULL, 0x4c5059aa9678fcc9ULL, 0xd92f98d7cfe87e16ULL, 0x40329fd2d283e2d3ULL},
    {0x56e7145ccb39b4a6ULL, 0x79825deadcbe3defULL, 0x3e516f05f02abbe0ULL, 0x532595f8bef5bd2dULL},
    {0x3b801e7d90f9b375ULL, 0xaada3338524be4d6ULL, 0x5f0b11a6bdbd3f25ULL, 0x04063ff85adb38c4ULL},
    {0x146391f8784685ceULL, 0x6975fe2172dbcd2cULL, 0x7bfaf2b2edc848d6ULL, 0x13c5c6b3afb23c0cULL},
    {0x245f9cbc1f88b5f3ULL, 0x5dfbb5c68ef4a333ULL, 0xa9ac7cdbc68f208fULL, 0x44448a9838255605ULL},
    {0x0db3e6ccbf7c975bULL, 0x9d463b98af4d41ecULL, 0x555e1ff59ab7a3e7ULL, 0x6154be202a31f630ULL},
    {0xbcd2a6e09538df40ULL, 0x290e2f0c95e6fafdULL, 0x37b754afe7fe2f1dULL, 0x500b5365d11e6548ULL},
    {0x6a4fac5435b444faULL, 0xa4c9d25df8a367daULL, 0xa33932bd4c0632ffULL, 0x038a3b43cfb507b5ULL},
    {0x25acfadbd37328caULL, 0xa2157fa336ffb229ULL, 0x432bc6f21ac4d49eULL, 0x60eb5b8db0894969ULL},
    {0x8a0719bd9fc1ac27ULL, 0x744144bb29716a74ULL, 0xffea9e0b541fcb9aULL, 0x4459ada388bb635fULL},
    {0xe7b5ec2bfbd35ce8ULL, 0xa99a0f8a35e37e7bULL, 0x312c2051a70cacc4ULL, 0x415444dfc9407c7dULL},
    {0x2c75ff0b8d27bcb7ULL, 0x00fc392e4413b9d7ULL, 0xef31d1fd8752020fULL, 0x6d5074c8e7a75dc5ULL},
    {0x250a9d0e4b092216ULL, 0x525a653781be1b5eULL, 0xe4381082889cdfb0ULL, 0x02536cde1d9f1a1cULL},
    {0x8ea72d687bb12408ULL, 0xa9ed127cb02387bcULL, 0x9c59d748e7669430ULL, 0x4e720080e9ced390ULL},
    {0x1f2fda6f3141e583ULL, 0x8d44592227fe5b46ULL, 0xe33cee1b81e59a5fULL, 0x22c666251ad8ae31ULL},
    {0xb9b58d8c5f0e466aULL, 0x5b1b4c801819d7ecULL, 0x0af53ae352a31e64ULL, 0x5bf3adda19e9b27bULL},
};

class IcicleNTTWrapper : public NTTWrapper {
    scalar_t* data_d = nullptr;
    scalar_t* output_d = nullptr;
    size_t size = 0;
    
    icicle::NTTConfig<scalar_t> config;
    icicle::ConfigExtension ntt_cfg_ext;
    
    bool domain_initialized = false;

public:
    std::string get_name() const override {
        return "Icicle";
    }

    void setup(const Scalar* data, size_t N) override {
        size = N;
        
        // Find log2 of N for NTT root of unity
        int log2_n = 0;
        size_t temp = N;
        while (temp >>= 1) log2_n++;
        
        icicle::NTTInitDomainConfig ntt_init_domain_cfg = icicle::default_ntt_init_domain_config();
        // Use Sppark/Bellperson/arkworks-compatible primitive root of unity.
        // Sppark stores roots in Montgomery form; convert to canonical first,
        // then let ntt_init_domain handle its own internal conversion.
        scalar_t basic_root;
        std::memcpy(&basic_root, kSpparkRoots[log2_n], sizeof(uint64_t) * 4);
        basic_root = basic_root.from_montgomery();
        ICICLE_CHECK(icicle::ntt_init_domain(basic_root, ntt_init_domain_cfg));
        domain_initialized = true;

        ICICLE_CHECK(icicle_malloc(reinterpret_cast<void**>(&data_d), sizeof(scalar_t) * N));
        ICICLE_CHECK(icicle_malloc(reinterpret_cast<void**>(&output_d), sizeof(scalar_t) * N));

        // Data from file is in canonical form; Icicle scalar_t uses Montgomery form.
        // Convert canonical -> Montgomery before copying to device.
        std::vector<scalar_t> host_input(N);
        std::memcpy(host_input.data(), data, sizeof(Scalar) * N);
        for (size_t i = 0; i < N; ++i) {
            host_input[i] = host_input[i].to_montgomery();
        }
        ICICLE_CHECK(icicle_copy(data_d, host_input.data(), sizeof(scalar_t) * N));

        config = icicle::default_ntt_config<scalar_t>();
        config.are_inputs_on_device = true;
        config.are_outputs_on_device = true;
        config.ext = &ntt_cfg_ext;
    }

    double run_ntt() override {
        if (size == 0) return 0.0;
        
        CudaTimer timer;
        timer.start();
        
        ICICLE_CHECK(icicle::ntt(data_d, size, icicle::NTTDir::kForward, config, output_d));
        
        cudaDeviceSynchronize();
        
        return timer.stop();
    }

    bool get_ntt_result(Scalar* out, size_t n) override {
        if (!output_d || !out || n != size) return false;
        std::vector<scalar_t> host_out(n);
        ICICLE_CHECK(icicle_copy(host_out.data(), output_d, sizeof(scalar_t) * n));
        // Icicle NTT produces Montgomery form output; convert to canonical to match
        // Bellperson/Sppark/arkworks reference format.
        for (size_t i = 0; i < n; ++i) {
            auto v = host_out[i].from_montgomery();
            std::memcpy(out[i].val, v.limbs_storage.limbs, sizeof(out[i].val));
        }
        return true;
    }

    void cleanup() override {
        if (data_d) { icicle_free(data_d); data_d = nullptr; }
        if (output_d) { icicle_free(output_d); output_d = nullptr; }
        
        if (domain_initialized) {
            icicle::ntt_release_domain<scalar_t>();
            domain_initialized = false;
        }
    }
};
