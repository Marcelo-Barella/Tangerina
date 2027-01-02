from typing import Optional

import discord

VOICE_CHANNEL_TOOLS = frozenset({"EnterChannel", "MusicPlay", "MusicSpotifyPlay", "TTSSpeak"})
CALLER_TOOLS = VOICE_CHANNEL_TOOLS | {"GET_UserVoiceChannel", "SEND_Mensagem"}


def find_caller_voice_channel_id(guild: Optional[discord.Guild], user_id: Optional[int]) -> Optional[int]:
    if guild is None or user_id is None:
        return None
    for channel in (*guild.voice_channels, *guild.stage_channels):
        if user_id in channel.voice_states:
            return channel.id
    return None


def find_guild_channel(guild: discord.Guild, channel_id: int) -> Optional[discord.abc.Messageable]:
    channel = guild.get_channel_or_thread(channel_id)
    if channel is None or channel.guild.id != guild.id:
        return None
    if not isinstance(channel, (discord.TextChannel, discord.VoiceChannel, discord.StageChannel, discord.Thread)):
        return None
    return channel


async def find_caller(guild: discord.Guild, user_id: int) -> Optional[discord.Member]:
    member = guild.get_member(user_id)
    if member is not None:
        return member
    try:
        return await guild.fetch_member(user_id)
    except discord.HTTPException:
        return None


async def _is_thread_member(thread: discord.Thread, user_id: int) -> bool:
    try:
        await thread.fetch_member(user_id)
    except discord.HTTPException:
        return False
    return True


async def can_write(channel: discord.abc.Messageable, member: discord.Member) -> bool:
    try:
        permissions = channel.permissions_for(member)
    except discord.ClientException:
        return False
    if not permissions.view_channel:
        return False
    if isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
        return permissions.connect and permissions.send_messages
    if not isinstance(channel, discord.Thread):
        return permissions.send_messages
    if not permissions.send_messages_in_threads:
        return False
    if permissions.manage_threads:
        return True
    if channel.locked:
        return False
    return not channel.is_private() or await _is_thread_member(channel, member.id)
