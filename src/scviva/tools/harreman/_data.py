HARREMAN_DATA_BASE_URL = "https://exampledata.scverse.org/scvi-tools/harreman"

HARREMAN_DATA_HASHES = {
    "CellChatDB/complex_input_CellChatDB_v2_human.csv": (
        "sha256:3d683825466f69a8f4f3bfb323028168e5fd2bc99fd4641b1ad10271a27aad40"
    ),
    "CellChatDB/complex_input_CellChatDB_v2_mouse.csv": (
        "sha256:90e285fd737ed5919e8f7debbbc1b7270350997c16026da38c1360d229a1ed2e"
    ),
    "CellChatDB/interaction_input_CellChatDB_v2_human.csv": (
        "sha256:4e04eeb9afc062c1742df26cffde68005ffa5931b86187f7a50ef583b3ea7cb5"
    ),
    "CellChatDB/interaction_input_CellChatDB_v2_mouse.csv": (
        "sha256:48b3b493c624b267b88a8dc709dbac81c3e6c601a5d0346f3073ce50a0abb1bc"
    ),
    "HarremanDB/v2/HarremanDB_human.csv": (
        "sha256:3605433d703b0f5d84873c800429f29fc5bf5bd852de1af31f2a6409d4c362f7"
    ),
    "HarremanDB/v2/HarremanDB_human_extracellular.csv": (
        "sha256:8efbcff7f8f3af309b5fa502244374ccf6f3fbcc085f696fd241cd4b174b309b"
    ),
    "HarremanDB/v2/HarremanDB_mouse.csv": (
        "sha256:1b1a220ad17be2a1f8849d5db93be824e3884baeff307a740ef3a2d12e6036fe"
    ),
    "HarremanDB/v2/HarremanDB_mouse_extracellular.csv": (
        "sha256:6d752f616329e93b954192f822d0baf20ba335291073fc3911d762ed85c89a13"
    ),
    "HarremanDB/v2/Heterodimer_info_human.csv": (
        "sha256:e2e5f53a0fcdeebedd012c9c9924a8a4ff451e3ba0658d37f56f11450651b063"
    ),
    "HarremanDB/v2/Heterodimer_info_mouse.csv": (
        "sha256:1476262cd088c64f3e7852358082f776867c8a9231f0b01335516424d07253c9"
    ),
    "datasets/Liu_et_al_human_lung.h5ad": (
        "sha256:e75a13e6931194968c5ec83a986acf63addcefde8bbfc13039b76e5112d52d5e"
    ),
    "datasets/Liu_et_al_human_lung_Puck_200727_08.h5ad": (
        "sha256:a221f88cc5473f371768ac3c41d80b602f865e1b2644183829a8a595570a0d51"
    ),
    "datasets/Liu_et_al_human_lung_Puck_200727_09.h5ad": (
        "sha256:c6b8d27c23c21373542c7501fa84d4543eb2abd0fab9101ade69264059c3902a"
    ),
    "datasets/Liu_et_al_human_lung_Puck_200727_10.h5ad": (
        "sha256:54df57d215ad7d0c465e50f963b467b9b20c2970a94394df49489f9a86628dcc"
    ),
    "datasets/Liu_et_al_human_lung_Puck_220408_13.h5ad": (
        "sha256:78bfe2e057ea8d35c03eeb81731979abc07c9c00f2707c7b18e388c71541fa82"
    ),
    "datasets/Liu_et_al_human_lung_Puck_220408_14.h5ad": (
        "sha256:6e6c4df98b52cbbe386124626c45b5134a5af63be01607339263f882dd78f5a8"
    ),
    "datasets/Liu_et_al_human_lung_Puck_220408_15.h5ad": (
        "sha256:c3d0101de3911c009ad0897e0dbd7ceb430b58ecc44218f12fb7892f6c81f100"
    ),
    "datasets/Liu_et_al_human_lung_Puck_220408_20.h5ad": (
        "sha256:2cfcbd0331d4730f34640284fb8324654fd5856a48f6488521c7e71a06d9973b"
    ),
    "datasets/Parigi_et_al_mouse_colon_d0.h5ad": (
        "sha256:32467aca0f5dd4781e3c231b1c056d0156230b5df946b5f1d6028caabff487fc"
    ),
    "datasets/Parigi_et_al_mouse_colon_d14.h5ad": (
        "sha256:86b0bc9613c673ec5d153ed78d7150443691d02fd6a4f00e50314071e093d66c"
    ),
    "datasets/Parigi_et_al_mouse_colon_unrolled.h5ad": (
        "sha256:de312840a7fcd3252cc558906e505c4dcfbd7159fa658669c465c2efc50b10db"
    ),
    "metabolic_genes/human_metabolic_genes.csv": (
        "sha256:e9b726a2d06f63e822c3ed323d5a67628e12c7921eb46599a9a3a718849eb807"
    ),
    "metabolic_genes/mouse_metabolic_genes.csv": (
        "sha256:cc0093c42fab75a3a3310cd12f63ede6a5a0d400a5ca679114b11cbba8b1f1aa"
    ),
}


def harreman_data_url(directory: str, fname: str) -> str:
    """Return the public exampledata URL for a Harreman data file."""
    return f"{HARREMAN_DATA_BASE_URL}/{directory}/{fname}"


def harreman_data_hash(directory: str, fname: str) -> str:
    """Return the registered SHA256 hash for a Harreman data file."""
    path = f"{directory}/{fname}"
    try:
        return HARREMAN_DATA_HASHES[path]
    except KeyError as err:
        raise ValueError(f"No hash registered for Harreman data file: {path}") from err
