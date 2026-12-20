// crates/paneldml-stata/vendor/spi/spi_mock.c
// Lightweight in-memory Stata Plugin Interface mock for testing outside Stata.
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MOCK_MAX_OBS 2048
#define MOCK_MAX_VARS 16

static int32_t g_in1 = 1;
static int32_t g_in2 = 0;
static double g_data[MOCK_MAX_VARS][MOCK_MAX_OBS];
static double g_last_scalar = 0.0;
static int32_t g_scalar_writes = 0;
static int32_t g_matrix_writes = 0;

void mock_spi_reset(int32_t n_obs) {
    g_in1 = 1;
    g_in2 = n_obs > MOCK_MAX_OBS ? MOCK_MAX_OBS : n_obs;
    g_last_scalar = 0.0;
    g_scalar_writes = 0;
    g_matrix_writes = 0;
    memset(g_data, 0, sizeof(g_data));
}

void mock_spi_set_cell(int32_t var_1based, int32_t obs_1based, double val) {
    if (var_1based >= 1 && var_1based <= MOCK_MAX_VARS && obs_1based >= 1 && obs_1based <= MOCK_MAX_OBS) {
        g_data[var_1based - 1][obs_1based - 1] = val;
    }
}

double mock_spi_last_scalar(void) { return g_last_scalar; }
int32_t mock_spi_scalar_writes(void) { return g_scalar_writes; }
int32_t mock_spi_matrix_writes(void) { return g_matrix_writes; }

int32_t spi_pginit(void *p) { (void)p; return 0x00030000; }
int32_t spi_in1(void) { return g_in1; }
int32_t spi_in2(void) { return g_in2; }
uint8_t spi_ifobs(int32_t obs) { return (obs >= g_in1 && obs <= g_in2) ? 1 : 0; }

int32_t spi_vdata(int32_t var, int32_t obs, double *z) {
    if (var < 1 || var > MOCK_MAX_VARS || obs < 1 || obs > MOCK_MAX_OBS) return 1;
    *z = g_data[var - 1][obs - 1];
    return 0;
}

int32_t spi_vstore(int32_t var, int32_t obs, double v) {
    if (var < 1 || var > MOCK_MAX_VARS || obs < 1 || obs > MOCK_MAX_OBS) return 1;
    g_data[var - 1][obs - 1] = v;
    return 0;
}

uint8_t spi_is_missing(double z) { return isnan(z) || isinf(z) ? 1 : 0; }

int32_t spi_mat_store(char *mat, int32_t row, int32_t col, double v) {
    (void)mat; (void)row; (void)col; (void)v;
    g_matrix_writes++;
    return 0;
}

int32_t spi_scal_save(char *scal, double v) {
    (void)scal;
    g_last_scalar = v;
    g_scalar_writes++;
    return 0;
}

int32_t spi_macro_save(char *mac, char *val) {
    (void)mac; (void)val;
    return 0;
}

int32_t spi_display(char *s) { (void)s; return 0; }
int32_t spi_error(char *s) { (void)s; return 0; }
