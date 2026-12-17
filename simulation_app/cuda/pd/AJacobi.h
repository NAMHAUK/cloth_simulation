#pragma once

#include "pd/CSRMatrix.h"

struct AProduct
{
    std::uint32_t k;
    double value;
};

struct AJacobiOperator
{
    CSRMatrix squared_R;
    AProduct* products = nullptr;
    std::uint32_t* product_offsets = nullptr;

    void release_buffers();
};

void build_squared_R(AJacobiOperator& matrix, CSRMatrix B, std::uint32_t row_count);
void update_squared_R(AJacobiOperator matrix, const double* inverse_diagonal);
