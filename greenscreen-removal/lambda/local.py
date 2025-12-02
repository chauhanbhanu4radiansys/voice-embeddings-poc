import json
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from handler import handler

DEFAULT_EVENT = {
    'id': '__id__', 
    'tenant': 'vfxai', 
    'bucket': '__bucket__', 
    'snsTopicArn': '__snsTopicArn__', 
    'inFilePath': '__inFilePath__',
    'outFilePath': '__outFilePath__',
    'backgroundColor': '__backgroundColor__',
    'backgroundImage': '__backgroundImage__'
}
