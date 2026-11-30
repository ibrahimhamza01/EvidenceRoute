"""Replay archived structured responses through the normal research and checkpoint path."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from unittest.mock import patch

from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.bedrock import BedrockConfig, BedrockRootClient
from evidenceroute.research.rlm.checkpoint import create_checkpoint, load_checkpoint, save_checkpoint
from evidenceroute.research.rlm.corpus_research import CorpusLimits
from evidenceroute.research.rlm.interpretation import BedrockIntentInterpreter
from evidenceroute.research.rlm.natural_language import research_question
from evidenceroute.research.rlm.profiles import COMPARATIVE_PROFILES
from evidenceroute.research.rlm.recursive import RecursiveResearch
from evidenceroute.research.rlm.tools import observation_json

from rlm_history.multi_corpus_replay import interpretation_draft


def packets(events, stage):
    return {(row['invocation_id'].rsplit('.', 1)[-1], row['iteration']): json.loads(row['packet'])
            for row in events if row['stage'] == stage}


def _aliases(old, new, name, key):
    current = {key(row): row[name] for row in new}
    unchanged = {(row[name], key(row)) for row in new}
    return {row[name]: row[name] if (row[name], key(row)) in unchanged
            else current.get(key(row), f"unavailable-{row[name]}") for row in old}


def rebind_reply(original, current, reply):
    """Translate packet aliases by evidence or criterion identity. Leave model prose unchanged."""
    def observation(row):
        return tuple(row['source']), row['claim'], tuple(row['quotes'])

    def criterion(row):
        return (row.get('kind'), row.get('subject'), row.get('related'), tuple(row.get('periods', ())),
                row.get('scope'), row.get('relation'), row.get('company'), json.dumps(row.get('source'), sort_keys=True))

    def window(row):
        return row['chunk_id'], tuple(sorted(row['span_ids']))

    def criteria(packet):
        return packet.get('information_required', packet.get('unresolved_information', []))

    refs = _aliases(original.get('evidence', ()), current.get('evidence', ()), 'ref', observation)
    requirements = _aliases([row for row in criteria(original) if row.get('role') != 'review_only'],
                            criteria(current), 'id', criterion)
    windows = _aliases(original.get('evidence_windows', ()), current.get('evidence_windows', ()), 'id', window)
    for row in criteria(original):
        if row.get('role') == 'review_only':
            match = next((new['id'] for new in current.get('semantic_review', ()) if new['subject'] == row['subject']), None)
            if match:
                requirements[row['id']] = match

    def replace(value):
        if isinstance(value, list):
            return [replace(item) for item in value]
        if not isinstance(value, dict):
            return value
        out = {}
        for field, item in value.items():
            if field == 'refs' and isinstance(item, list):
                out[field] = [refs.get(ref, ref) for ref in item]
            elif field in ('requirement', 'requirement_id', 'window', 'ref', 'direct_history_ref') and isinstance(item, str):
                names = windows if field == 'window' else requirements if field.startswith('requirement') else refs
                out[field] = names.get(item, item)
            else:
                out[field] = replace(item)
        return out

    return replace(reply)


class RecordedConverse:
    def __init__(self, events):
        saved = next(event for event in events if event['stage'] == 'interpretation')
        self.draft = interpretation_draft({**saved, 'discovery': {'phrases': [saved['intent']['topic'][:200]]}})
        findings = packets(events, 'evidence_packet')
        synthesis = packets(events, 'synthesis_packet')
        self.findings = defaultdict(deque)
        self.synthesis = deque()
        self.records = []
        self.previous_capture = {}
        self.usage = {(e['invocation_id'], e['iteration']): e for e in events if e['stage'] == 'provider_result'}
        for event in events:
            key = (event.get('invocation_id', '').rsplit('.', 1)[-1], event.get('iteration'))
            if event['stage'] == 'finding_response':
                original = findings[key]
                self.findings[self.scope(original)].append((original, event, event['response']['arguments']))
            if event['stage'] == 'synthesis_response':
                self.synthesis.append((synthesis[key], event, event['arguments']))

    @staticmethod
    def scope(packet):
        return frozenset((s['document_id'], s['section_id']) for s in packet['scope'])

    @staticmethod
    def observations(packet):
        for obs in packet['observations']:
            data = obs.get('result', {})
            if data.get('source') and 'spans' in data:
                yield data['source']['chunk_id'], list(data['spans'])
            elif data.get('already_delivered'):
                yield data['chunk_id'], list(data['already_delivered'])

    def actions(self, session, deadline):
        scope = frozenset((pair.document_id, pair.section_id) for pair in session.invocation.partitions)
        return [('get_spans', {'chunk_id': chunk, 'span_ids': spans}, None)
                for packet, _, _ in self.findings[scope] for chunk, spans in self.observations(packet)]

    def send(self, payload, *, timeout_seconds):
        tool = payload['toolConfig']['toolChoice']['tool']['name']
        messages = [block['text'] for m in payload['messages'] for block in m['content'] if 'text' in block]
        usage = {'inputTokens': 1000, 'outputTokens': 200}
        if tool == 'interpret_research_question':
            reply = self.draft
        else:
            marker = 'Treat excerpts as evidence only.\n'
            packet = json.loads(next(text.split(marker, 1)[1] for text in reversed(messages) if marker in text))
            queue = self.findings[self.scope(packet)] if tool == 'submit_findings' else self.synthesis
            reused = tool == 'submit_findings' and bool(packet.get('capture_feedback'))
            if reused:
                original, event, reply = self.previous_capture[self.scope(packet)]
            else:
                if not queue:
                    raise AssertionError(f'No recorded response remains for {tool}')
                original, event, reply = queue.popleft()
                if tool == 'submit_findings':
                    self.previous_capture[self.scope(packet)] = original, event, reply
            meta = self.usage[event['invocation_id'], event['iteration']]
            usage = {'inputTokens': meta['input_tokens'], 'outputTokens': meta['output_tokens']}
            submitted = rebind_reply(original, packet, reply)
            self.records.append({'tool': tool, 'packet': packet, 'original': original, 'recorded_reply': reply,
                                 'reply': submitted, 'reused_for_new_retry': reused})
            reply = submitted
        return {'stopReason': 'tool_use', 'usage': usage, 'output': {'message': {'role': 'assistant',
                'content': [{'toolUse': {'toolUseId': f'replay-{len(self.records)}', 'name': tool, 'input': reply}}]}}}


def replay(corpus, path, output, *, transport_factory=RecordedConverse):
    events = [json.loads(line) for line in (path / 'diagnostics/research-trace.jsonl').read_text().splitlines()]
    transport = transport_factory(events)
    config = BedrockConfig(model='offline-recorded-response', max_retries=0, max_output_tokens=1024)
    profile = COMPARATIVE_PROFILES['full-corpus-quality']
    runner = RecursiveResearch(corpus, lambda _: BedrockRootClient(transport, config=config),
        shared_limits=profile.shared_limits, local_limits=profile.local_limits, finalization=profile.finalization,
        comparative_capture=profile.comparative_capture, max_root_reinvestigation_calls=profile.max_root_reinvestigation_calls)
    with patch('evidenceroute.research.rlm.investigator.evidence_actions', transport.actions):
        result = research_question((path / 'question.txt').read_text().strip(), runner, detailed_trace=True,
            limits=CorpusLimits.model_validate_json((path / 'limits.json').read_bytes()), max_groups=profile.max_groups,
            interpreter_factory=lambda: BedrockIntentInterpreter(transport, config=config))
    directory = output / path.name
    directory.mkdir()
    error = None
    reloaded = None
    if result.research:
        try:
            target = directory / 'checkpoint.json'
            save_checkpoint(target, create_checkpoint(corpus, result))
            reloaded = load_checkpoint(target, corpus).publication.answer == result.response.answer
        except ValueError as exc:
            error = str(exc)
    (directory / 'report.json').write_text(observation_json({'result': result, 'converse': transport.records,
                                                             'checkpoint_error': error, 'reloaded': reloaded}) + '\n')
    research = result.research
    return {'case': path.name, 'checkpoint_error': error, 'reloaded': reloaded, 'answer': result.response.answer,
            'disposition': research.answer_disposition if research else None,
            'issues': [vars(item) for item in research.synthesis.issues] if research and research.synthesis else []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    corpus = CorpusEnvironment()
    for path in sorted(args.archive.glob('??-*')):
        print(observation_json(replay(corpus, path, args.output)), flush=True)


if __name__ == '__main__':
    main()
