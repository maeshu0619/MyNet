from collections import Counter
from experiments.route10.monitor import episodes as legacy_episodes


def episodes(history,length,*,extra_metrics=()):
    result=legacy_episodes(history,length,extra_metrics=extra_metrics)
    for i,row in enumerate(result):
        block=history[i*length:(i+1)*length]
        row.update(episode_seconds=sum(x['seconds'] for x in block),
                   new_actual_total=sum(x['new_actual'] for x in block),
                   cache_total=sum(x['reused'] for x in block),keep_rate=sum(x.get('keep',x['family']=='Keep') for x in block)/length)
        for key,field in (('root_family','root_action'),('first_family','first_action')):
            counts=Counter(x.get(field,{}).get('family','unknown') for x in block)
            row.update({key+'_'+name:n/length for name,n in counts.items()})
    return result
