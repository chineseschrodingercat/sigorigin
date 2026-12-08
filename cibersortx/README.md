# CIBERSORTx comparison in IMvigor210

This workflow evaluates the outcome-group imputation and simulation described in the NeutIFN-15 paper, and a separate outcome-blind, patient-level HiRes comparison. The repository supplies the host workflow and the R scoring recipe. Stanford distributes CIBERSORTx and grants its own execution permissions. The GSVA source is downloaded from the upstream, pinned commit during the scoring image build. [Benguigui et al., STAR Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10864002/) · [Supplementary Figure S10](https://pmc-oa-opendata.s3.amazonaws.com/PMC10864002.1/mmc1.pdf#page=21) · [Vendor protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC7695353/)

## Prepare the three study inputs

Use Python 3.11 or later and run commands in this directory. The commands for fetch_clinical_release.py and imvigor_release.R in the legacy README download the IMvigor210 study object and independently verify its patient response key. Build the study files locally from that output.

    python -m pip install -r requirements.txt
    python prepare_inputs.py --legacy-root ../legacy
    python run.py check

Alternatively, the article's CIBERSORTx inputs archive can supply exactly the same files.

    python prepare_inputs.py --archive "/path/to/CIBERSORTx inputs.zip"

The hash-verified files remain in the local data directory. The measured mixture has 31,085 genes and 298 evaluable patients. The study object contains 348 specimens from 347 patients. Both specimens for the repeated patient lacked an evaluable response. Every evaluable patient has a unique key and a source response category confirmed against cBioPortal. The 199 fixed permutations retain the original group sizes of 68 and 230.

## Run an authorized vendor job

A Linux/amd64 Docker engine and a CIBERSORTx academic or other appropriate license are required. The scripts invoke the original vendor containers with a registered account. The academic service and its token application are maintained by Stanford. [Registration](https://cibersortx.stanford.edu/register.php) · [Token service](https://cibersortx.stanford.edu/getoken.php)

1. Place an authorized ten-column, linearly scaled signature matrix in incoming/LM10.tsv or pass its path with --lm10. The article specifies ten LM10 classes. The Stanford web protocol also offers an LM22 reference with a ten-class merging rule. The command-line branch here requires a numeric ten-column reference. An analysis using the standard merged web reference should record the mapping, order of fitting and all other settings for comparison to the original job.
2. Run python run.py setup to pull the pinned vendor containers and build the GSVA 1.47.3 scoring image. The build verifies the upstream source archive checksum, package version, and a scoring smoke test. On Windows, configure the registered account using Configure-Token.ps1; PowerShell stores the credential with the current Windows user profile. On other platforms, provision CSX_ACCOUNT and CSX_TOKEN through the local environment or secret manager. Keep credentials out of input files, scripts and version control.
3. In Windows PowerShell use the commands below. With previously provisioned environment variables on Linux, use python run.py pilot or python run.py all. The pilot estimates the observed groups, outcome-blind HiRes and three permuted assignments. The full run resumes verified steps and writes a configuration-specific directory under runs.

       ./Configure-Token.ps1
       ./Run.ps1 -Stage Pilot
       ./Run.ps1 -Stage All

The archived Stanford Group image contacts a legacy license URL. The local Docker relay transmits its validation request to the same Stanford service over verified TLS and forwards Stanford's response. It does not supply licenses or store account information.

## Interpretation and settings

The source-faithful branch estimates fractions, fits Group independently for each response class and uses its neutrophil mean and CV estimates in the stated negative-binomial parameterization. It repeats all outcome-dependent steps for each permuted assignment. GSVA scores refer to simulated profiles in this branch. HiRes uses all measured mixtures jointly before joining outcomes. Its patient-level scores and AUCs are reported separately.

settings.json records explicit choices for options unavailable from the paper, including the number of simulated profiles, filters and scorer settings. The original clinical job report, exact reference configuration, means/CVs and simulation code were unavailable for verification. The published Mariathasan result is 0.9681 for the imputed and simulated NeutIFN-15 profiles. The workflow’s implementation and dry-run tests do not establish that the original result has been reproduced.

The offline harness in qa/test_workflow.py tests interruption, resumption, corruption detection, patient keys, missing targets and relabeling. It uses mock vendor outputs and a test scorer. Run it after staging the local study inputs. The optional qa/measure_bulk.py uses GSEApy for a separately labeled measured-bulk control.
