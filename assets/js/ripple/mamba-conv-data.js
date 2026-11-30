window.MambaConvData = {
  "groups": [
    {
      "id": "llama2_1x",
      "tokenizer": "Llama 2",
      "tpp": 20,
      "fit": {
        "E": 0.57,
        "K": 1.6135028207620714,
        "alpha": 0.06898942741858162,
        "rmse": 0.0042616956413095985,
        "compute_ref": 1e+20,
        "compute_min": 712878709027110912,
        "compute_max": 12707145398989357056,
        "fit_scales": [
          "90M",
          "125M",
          "350M"
        ],
        "holdout": {
          "scale": "760M",
          "loss": 2.2401,
          "prediction": 2.238693531247804,
          "fit_scales": [
            "90M",
            "125M",
            "350M"
          ]
        },
        "fixed_floor": true
      },
      "rows": [
        {
          "scale": "90M",
          "variant": "baseline",
          "compute": 712878709027110912,
          "loss": 2.83696,
          "ce": 1.0149662815493683,
          "extrapolated": false
        },
        {
          "scale": "125M",
          "variant": "baseline",
          "compute": 1180657892840177664,
          "loss": 2.76865,
          "ce": 0.9548801934449599,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "baseline",
          "compute": 12707145398989357056,
          "loss": 2.42985,
          "ce": 1.0034444871044095,
          "extrapolated": true
        },
        {
          "scale": "760M",
          "variant": "baseline",
          "compute": 61414939802399145984,
          "loss": 2.2401,
          "ce": 0.987862230260794,
          "extrapolated": true
        },
        {
          "scale": "90M",
          "variant": "no_conv",
          "compute": 712878709027110912,
          "loss": 2.97985,
          "ce": 0.41847140683104406,
          "extrapolated": true
        },
        {
          "scale": "125M",
          "variant": "no_conv",
          "compute": 1180657892840177664,
          "loss": 2.87137,
          "ce": 0.49261598906816834,
          "extrapolated": true
        },
        {
          "scale": "350M",
          "variant": "no_conv",
          "compute": 12707145398989357056,
          "loss": 2.49502,
          "ce": 0.6090981454417783,
          "extrapolated": false
        },
        {
          "scale": "90M",
          "variant": "bc_bias",
          "compute": 713315139981410304,
          "loss": 2.86512,
          "ce": 0.8481456245935527,
          "extrapolated": true
        },
        {
          "scale": "125M",
          "variant": "bc_bias",
          "compute": 1181433460854620160,
          "loss": 2.77266,
          "ce": 0.9293790476503879,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "bc_bias",
          "compute": 12714445881319882752,
          "loss": 2.42816,
          "ce": 1.01617078515819,
          "extrapolated": true
        },
        {
          "scale": "760M",
          "variant": "bc_bias",
          "compute": 61439402664806842368,
          "loss": 2.2369,
          "ce": 1.0153054511528683,
          "extrapolated": true
        }
      ]
    },
    {
      "id": "llama2_2x",
      "tokenizer": "Llama 2",
      "tpp": 40,
      "fit": {
        "E": 0.67,
        "K": 1.5222985251436052,
        "alpha": 0.07182371295449252,
        "rmse": 0.002697664628716479,
        "compute_ref": 1e+20,
        "compute_min": 1425757418054221824,
        "compute_max": 25414290797978714112,
        "fit_scales": [
          "90M",
          "125M",
          "350M"
        ],
        "holdout": {
          "scale": "760M",
          "loss": 2.1713,
          "prediction": 2.1699807303297876,
          "fit_scales": [
            "90M",
            "125M",
            "350M"
          ]
        },
        "fixed_floor": true
      },
      "rows": [
        {
          "scale": "90M",
          "variant": "baseline",
          "compute": 1425757418054221824,
          "loss": 2.73354,
          "ce": 1.0151892627246493,
          "extrapolated": false
        },
        {
          "scale": "125M",
          "variant": "baseline",
          "compute": 2361315785680355328,
          "loss": 2.66634,
          "ce": 0.9719154840464268,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "baseline",
          "compute": 25414290797978714112,
          "loss": 2.34926,
          "ce": 1.0035774419165522,
          "extrapolated": true
        },
        {
          "scale": "760M",
          "variant": "baseline",
          "compute": 122829879604798291968,
          "loss": 2.1713,
          "ce": 0.987834389401469,
          "extrapolated": true
        },
        {
          "scale": "90M",
          "variant": "no_conv",
          "compute": 1425757418054221824,
          "loss": 2.8526,
          "ce": 0.4649066221900489,
          "extrapolated": true
        },
        {
          "scale": "125M",
          "variant": "no_conv",
          "compute": 2361315785680355328,
          "loss": 2.7554,
          "ce": 0.5293225406874839,
          "extrapolated": true
        },
        {
          "scale": "350M",
          "variant": "no_conv",
          "compute": 25414290797978714112,
          "loss": 2.41363,
          "ce": 0.5944285967203757,
          "extrapolated": false
        },
        {
          "scale": "90M",
          "variant": "bc_bias",
          "compute": 1426630279962820608,
          "loss": 2.74483,
          "ce": 0.9403487489332323,
          "extrapolated": true
        },
        {
          "scale": "125M",
          "variant": "bc_bias",
          "compute": 2362866921709240320,
          "loss": 2.66816,
          "ce": 0.9590323570308245,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "bc_bias",
          "compute": 25428891762639765504,
          "loss": 2.35001,
          "ce": 0.9967849185106957,
          "extrapolated": true
        },
        {
          "scale": "760M",
          "variant": "bc_bias",
          "compute": 122878805329613684736,
          "loss": 2.16911,
          "ce": 1.0077159307478116,
          "extrapolated": true
        }
      ]
    },
    {
      "id": "llama3_1x",
      "tokenizer": "Llama 3",
      "tpp": 20,
      "fit": {
        "E": 1.5703957805526434,
        "K": 0.9977640510088545,
        "alpha": 0.12247029177993557,
        "rmse": 8.176570712655998e-12,
        "compute_ref": 1e+20,
        "compute_min": 1296338402597142528,
        "compute_max": 16367120540692905984,
        "fit_scales": [
          "90M",
          "125M",
          "350M"
        ],
        "holdout": {
          "scale": "760M",
          "loss": 2.60615,
          "prediction": 2.6061919818607744,
          "fit_scales": [
            "90M",
            "125M",
            "350M"
          ]
        }
      },
      "rows": [
        {
          "scale": "90M",
          "variant": "baseline",
          "compute": 1296338402597142528,
          "loss": 3.26928,
          "ce": 0.9999999999623483,
          "extrapolated": false
        },
        {
          "scale": "125M",
          "variant": "baseline",
          "compute": 1958294088654520320,
          "loss": 3.18558,
          "ce": 1.0000000000407923,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "baseline",
          "compute": 16367120540692905984,
          "loss": 2.81575,
          "ce": 1.0000000000564242,
          "extrapolated": false
        },
        {
          "scale": "760M",
          "variant": "baseline",
          "compute": 73678988156124266496,
          "loss": 2.60615,
          "ce": 1.0003310075543363,
          "extrapolated": true
        },
        {
          "scale": "90M",
          "variant": "no_conv",
          "compute": 1296338402597142528,
          "loss": 3.36869,
          "ce": 0.6285548902332024,
          "extrapolated": true
        },
        {
          "scale": "125M",
          "variant": "no_conv",
          "compute": 1958294088654520320,
          "loss": 3.26824,
          "ce": 0.6652914696744548,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "no_conv",
          "compute": 16367120540692905984,
          "loss": 2.88675,
          "ce": 0.6358898934719982,
          "extrapolated": false
        },
        {
          "scale": "90M",
          "variant": "bc_bias",
          "compute": 1296774833551441920,
          "loss": 3.29243,
          "ce": 0.8950731733122206,
          "extrapolated": true
        },
        {
          "scale": "125M",
          "variant": "bc_bias",
          "compute": 1959069656668962816,
          "loss": 3.19449,
          "ce": 0.955696455593486,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "bc_bias",
          "compute": 16374421023023431680,
          "loss": 2.81462,
          "ce": 1.0069906567146338,
          "extrapolated": true
        },
        {
          "scale": "760M",
          "variant": "bc_bias",
          "compute": 73703451018531962880,
          "loss": 2.60306,
          "ce": 1.0246950392954906,
          "extrapolated": true
        }
      ]
    },
    {
      "id": "llama3_2x",
      "tokenizer": "Llama 3",
      "tpp": 40,
      "fit": {
        "E": 1.4325011445292126,
        "K": 1.1442055186846403,
        "alpha": 0.11038657982601119,
        "rmse": 1.174480961894223e-10,
        "compute_ref": 1e+20,
        "compute_min": 2592676805194285056,
        "compute_max": 32734241081385811968,
        "fit_scales": [
          "90M",
          "125M",
          "350M"
        ],
        "holdout": {
          "scale": "760M",
          "loss": 2.53003,
          "prediction": 2.5287719455271285,
          "fit_scales": [
            "90M",
            "125M",
            "350M"
          ]
        }
      },
      "rows": [
        {
          "scale": "90M",
          "variant": "baseline",
          "compute": 2592676805194285056,
          "loss": 3.1449,
          "ce": 1.0000000005978436,
          "extrapolated": false
        },
        {
          "scale": "125M",
          "variant": "baseline",
          "compute": 3916588177309040640,
          "loss": 3.06867,
          "ce": 0.9999999995966888,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "baseline",
          "compute": 32734241081385811968,
          "loss": 2.72682,
          "ce": 1.0000000010684857,
          "extrapolated": false
        },
        {
          "scale": "760M",
          "variant": "baseline",
          "compute": 147357976312248532992,
          "loss": 2.53003,
          "ce": 0.9896637730193589,
          "extrapolated": true
        },
        {
          "scale": "90M",
          "variant": "no_conv",
          "compute": 2592676805194285056,
          "loss": 3.23683,
          "ce": 0.6226751492679493,
          "extrapolated": true
        },
        {
          "scale": "125M",
          "variant": "no_conv",
          "compute": 3916588177309040640,
          "loss": 3.14744,
          "ce": 0.6531441568451892,
          "extrapolated": true
        },
        {
          "scale": "350M",
          "variant": "no_conv",
          "compute": 32734241081385811968,
          "loss": 2.80184,
          "ce": 0.600243741874221,
          "extrapolated": false
        },
        {
          "scale": "90M",
          "variant": "bc_bias",
          "compute": 2593549667102883840,
          "loss": 3.15593,
          "ce": 0.9431770262543535,
          "extrapolated": true
        },
        {
          "scale": "125M",
          "variant": "bc_bias",
          "compute": 3918139313337925632,
          "loss": 3.07783,
          "ce": 0.9503060055452361,
          "extrapolated": false
        },
        {
          "scale": "350M",
          "variant": "bc_bias",
          "compute": 32748842046046863360,
          "loss": 2.72814,
          "ce": 0.9903666464519709,
          "extrapolated": true
        },
        {
          "scale": "760M",
          "variant": "bc_bias",
          "compute": 147406902037063925760,
          "loss": 2.52788,
          "ce": 1.007066509583724,
          "extrapolated": true
        }
      ]
    }
  ]
};
